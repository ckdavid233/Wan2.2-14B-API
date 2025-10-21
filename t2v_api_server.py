#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wan2.2 Text-to-Video API Server
支持8卡分布式推理的文生视频API服务
"""

import asyncio
import logging
import os
import sys
import warnings
from datetime import datetime
from typing import Optional
import uuid
import base64
import io

warnings.filterwarnings('ignore')

import torch
import torch.distributed as dist
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
import uvicorn

import wan
from wan.configs import SIZE_CONFIGS, WAN_CONFIGS
from wan.distributed.util import init_distributed_group
# 不再导入原始的save_video，我们将在下面定义自己的版本
# from wan.utils.utils import save_video

# 自定义的save_video函数，修复维度问题
def save_video(tensor,
               save_file=None,
               fps=16,  # 修复：使用正确的默认FPS值，与sample_fps一致
               suffix='.mp4',
               nrow=8,
               normalize=True,
               value_range=(-1, 1)):
    import os.path as osp
    import imageio
    import torch
    import torchvision
    from wan.utils.utils import rand_name
    
    # cache file
    cache_file = osp.join('/tmp', rand_name(
        suffix=suffix)) if save_file is None else save_file

    # save to cache
    try:
        # preprocess
        tensor = tensor.clamp(min(value_range), max(value_range))
        # 修复：沿着时间维度(维度1)分解而不是高度维度(维度2)
        tensor = torch.stack([
            torchvision.utils.make_grid(
                u, nrow=nrow, normalize=normalize, value_range=value_range)
            for u in tensor.unbind(1)  # 修复：从unbind(2)改为unbind(1)
        ],
                             dim=1).permute(1, 2, 3, 0)
        tensor = (tensor * 255).type(torch.uint8).cpu()

        # write video
        writer = imageio.get_writer(
            cache_file, fps=fps, codec='libx264', quality=8)
        for frame in tensor.numpy():
            writer.append_data(frame)
        writer.close()
    except Exception as e:
        logging.info(f'save_video failed, error: {e}')

    return cache_file


# 全局变量
wan_t2v_model = None
model_loaded = False
generation_queue = asyncio.Queue()
is_generating = False
cancelled_tasks = set()  # 存储被取消的任务ID

# API请求模型
class T2VRequest(BaseModel):
    prompt: str = Field(..., description="文本提示词")
    size: str = Field(default="1280*720", description="视频尺寸，格式：宽*高")
    frame_num: int = Field(default=49, description="视频帧数，必须是4n+1")
    sample_steps: int = Field(default=50, description="采样步数")
    sample_shift: float = Field(default=1.0, description="采样偏移因子")
    sample_guide_scale: float = Field(default=7.5, description="分类器自由引导尺度")
    seed: int = Field(default=-1, description="随机种子，-1表示随机生成")
    sample_solver: str = Field(default="unipc", description="采样求解器")

class T2VResponse(BaseModel):
    task_id: str = Field(..., description="任务ID")
    status: str = Field(..., description="任务状态：pending/processing/completed/failed")
    message: str = Field(default="", description="状态消息")
    video_path: Optional[str] = Field(None, description="生成的视频文件路径")
    generation_time: Optional[float] = Field(None, description="生成耗时（秒）")

# 任务状态存储
task_status = {}

# FastAPI应用
app = FastAPI(
    title="Wan2.2 Text-to-Video API",
    description="基于Wan2.2的文生视频API服务，支持8卡分布式推理",
    version="1.0.0"
)

def init_logging():
    """初始化日志 - 减少日志输出"""
    # 只输出到控制台，不生成日志文件
    logging.basicConfig(
        level=logging.WARNING,  # 只记录WARNING及以上级别的日志
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

def init_model():
    """初始化模型"""
    global wan_t2v_model, model_loaded
    
    rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = local_rank
    
    logging.info(f"Initializing model on rank {rank}, world_size {world_size}, local_rank {local_rank}")
    
    # 设置分布式环境
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        
        # 检查是否已经初始化了分布式进程组（torchrun会自动初始化）
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method="env://",
                rank=rank,
                world_size=world_size
            )
        
        # 初始化序列并行
        init_distributed_group()
    
    # 模型配置
    cfg = WAN_CONFIGS["t2v-A14B"]
    ckpt_dir = "./Wan2.2-T2V-A14B"  # 默认检查点目录
    
    # 检查检查点目录是否存在
    if not os.path.exists(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    
    logging.info("Creating WanT2V pipeline...")
    wan_t2v_model = wan.WanT2V(
        config=cfg,
        checkpoint_dir=ckpt_dir,
        device_id=device,
        rank=rank,
        t5_fsdp=True,  # 启用T5 FSDP
        dit_fsdp=True,  # 启用DiT FSDP
        use_sp=True,  # 启用序列并行
        t5_cpu=False,
        convert_model_dtype=False,
    )
    
    model_loaded = True
    logging.info("Model loaded successfully!")

# 全局任务队列，使用文件系统进行进程间通信
import json
import tempfile
import fcntl
import time

TASK_FILE = "/tmp/wan_t2v_tasks.json"
TASK_LOCK_FILE = "/tmp/wan_t2v_tasks.lock"
TASK_PROCESSED_FILE = "/tmp/wan_t2v_processed.json"

def write_task_to_file(task_id: str, request_dict: dict):
    """将任务写入共享文件"""
    task_data = {
        "task_id": task_id,
        "request": request_dict,
        "timestamp": time.time()
    }
    
    # 使用文件锁确保原子性写入
    with open(TASK_LOCK_FILE, 'w') as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            with open(TASK_FILE, 'w') as f:
                json.dump(task_data, f)
            # 清空已处理记录
            if os.path.exists(TASK_PROCESSED_FILE):
                os.remove(TASK_PROCESSED_FILE)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

def read_task_from_file():
    """从共享文件读取任务"""
    try:
        if not os.path.exists(TASK_FILE):
            return None
            
        rank = int(os.getenv("RANK", 0))
        
        with open(TASK_LOCK_FILE, 'w') as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                # 检查当前rank是否已经处理过这个任务
                processed_ranks = set()
                if os.path.exists(TASK_PROCESSED_FILE):
                    with open(TASK_PROCESSED_FILE, 'r') as f:
                        processed_data = json.load(f)
                        processed_ranks = set(processed_data.get("processed_ranks", []))
                
                if rank in processed_ranks:
                    return None  # 已经处理过
                
                # 读取任务数据
                with open(TASK_FILE, 'r') as f:
                    task_data = json.load(f)
                
                # 标记当前rank已处理
                processed_ranks.add(rank)
                processed_data = {
                    "task_id": task_data["task_id"],
                    "processed_ranks": list(processed_ranks)
                }
                
                with open(TASK_PROCESSED_FILE, 'w') as f:
                    json.dump(processed_data, f)
                
                # 如果所有8个rank都处理完了，删除任务文件
                if len(processed_ranks) >= 8:
                    if os.path.exists(TASK_FILE):
                        os.remove(TASK_FILE)
                    if os.path.exists(TASK_PROCESSED_FILE):
                        os.remove(TASK_PROCESSED_FILE)
                
                return task_data
            except (json.JSONDecodeError, FileNotFoundError):
                return None
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except Exception:
        return None

async def generate_video_task(task_id: str, request: T2VRequest):
    """异步视频生成任务 - 所有进程都参与推理"""
    global wan_t2v_model, task_status, is_generating, cancelled_tasks
    
    rank = int(os.getenv("RANK", 0))
    
    try:
        # 检查任务是否已被取消
        if task_id in cancelled_tasks:
            if rank == 0:
                task_status[task_id]["status"] = "cancelled"
                task_status[task_id]["message"] = "任务已被取消"
            return
        
        # 只在主进程更新任务状态
        if rank == 0:
            task_status[task_id]["status"] = "processing"
            task_status[task_id]["message"] = "正在生成视频..."
        
        # 处理随机种子
        if request.seed == -1:
            import random
            seed = random.randint(0, sys.maxsize) if rank == 0 else 0
        else:
            seed = request.seed if rank == 0 else 0
        
        # 在分布式环境中同步种子和任务参数
        if dist.is_initialized():
            # 同步种子
            seed_tensor = torch.tensor([seed], dtype=torch.long, device=f'cuda:{rank}')
            dist.broadcast(seed_tensor, src=0)
            seed = seed_tensor.item()
            
            # 同步任务参数（使用字符串广播）
            if rank == 0:
                import json
                task_json = json.dumps(request.dict())
                task_bytes = task_json.encode('utf-8')
                task_size = torch.tensor([len(task_bytes)], dtype=torch.long, device=f'cuda:{rank}')
                dist.broadcast(task_size, src=0)
                
                # 广播任务数据
                task_tensor = torch.frombuffer(task_bytes, dtype=torch.uint8).cuda(rank)
                dist.broadcast(task_tensor, src=0)
            else:
                # 接收任务大小
                task_size = torch.tensor([0], dtype=torch.long, device=f'cuda:{rank}')
                dist.broadcast(task_size, src=0)
                
                # 接收任务数据
                task_tensor = torch.zeros(task_size.item(), dtype=torch.uint8, device=f'cuda:{rank}')
                dist.broadcast(task_tensor, src=0)
                
                # 解析任务参数
                task_bytes = task_tensor.cpu().numpy().tobytes()
                task_json = task_bytes.decode('utf-8')
                import json
                request_dict = json.loads(task_json)
                request = T2VRequest(**request_dict)
        
        # 减少日志输出，只在rank 0输出关键信息
        if rank == 0:
            print(f"Task {task_id}: Starting video generation")
        
        start_time = datetime.now()
        
        # Define progress callback function with cancellation check
        def progress_callback(current_step, total_steps):
            # 检查任务是否被取消
            if task_id in cancelled_tasks:
                if rank == 0:
                    task_status[task_id]["status"] = "cancelled"
                    task_status[task_id]["message"] = "任务已被取消"
                raise Exception(f"Task {task_id} was cancelled")
            
            if rank == 0:  # Only rank 0 updates progress
                progress = int((current_step / total_steps) * 100)
                task_status[task_id]["progress"] = progress
                task_status[task_id]["total_steps"] = total_steps
                # 减少日志输出，只在关键进度点输出
                if current_step % 10 == 0 or current_step == total_steps:
                    print(f"Task {task_id} progress: {progress}% ({current_step}/{total_steps})")
        
        # Convert size format from 'x' to '*' if needed
        size_key = request.size.replace('x', '*') if 'x' in request.size else request.size
        
        # 所有进程都参与视频生成（分布式推理）
        video = wan_t2v_model.generate(
            input_prompt=request.prompt,
            size=SIZE_CONFIGS[size_key],
            frame_num=request.frame_num,
            shift=request.sample_shift,
            sample_solver=request.sample_solver,
            sampling_steps=request.sample_steps,
            guide_scale=request.sample_guide_scale,
            seed=seed,
            progress_callback=progress_callback
        )
        
        end_time = datetime.now()
        generation_time = (end_time - start_time).total_seconds()
        
        # 只在主进程保存视频和更新状态
        if rank == 0:
            # 创建输出目录
            output_dir = "outputs"
            os.makedirs(output_dir, exist_ok=True)
            
            # 生成文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"t2v-A14B_{request.size}_{request.frame_num}_{request.prompt[:20]}_{timestamp}.mp4"
            video_path = os.path.join(output_dir, filename)
            
            # 保存视频
            save_video(video, video_path)
            
            # 更新任务状态
            task_status[task_id].update({
                "status": "completed",
                "message": "视频生成完成",
                "video_path": video_path,
                "generation_time": generation_time
            })
            
            logging.info(f"Task {task_id} completed. Video saved to: {video_path}")
        
        # 清理显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 分布式同步，确保所有进程完成
        if dist.is_initialized():
            dist.barrier()
        
        # 只在主进程重置生成状态
        if rank == 0:
            is_generating = False
            
    except Exception as e:
        logging.error(f"Rank {rank} - Task {task_id} failed: {str(e)}")
        if rank == 0:
            task_status[task_id].update({
                "status": "failed",
                "message": f"生成失败: {str(e)}"
            })
            is_generating = False
        
        # 分布式同步，确保所有进程都知道任务失败
        if dist.is_initialized():
            dist.barrier()
        
        raise e
        
        end_time = datetime.now()
        generation_time = (end_time - start_time).total_seconds()
        
        # 只在主进程保存视频和更新状态
        if rank == 0 and video is not None:
            # 生成文件名
            formatted_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            formatted_prompt = request.prompt.replace(" ", "_").replace("/", "_")[:30]
            video_filename = f"t2v_{task_id}_{formatted_prompt}_{formatted_time}.mp4"
            video_path = os.path.join("outputs", video_filename)
            
            # 确保输出目录存在
            os.makedirs("outputs", exist_ok=True)
            
            # 保存视频
            cfg = WAN_CONFIGS["t2v-A14B"]
            save_video(
                tensor=video[None],
                save_file=video_path,
                fps=cfg.sample_fps,
                nrow=1,
                normalize=True,
                value_range=(-1, 1)
            )
            
            # 更新任务状态
            task_status[task_id]["status"] = "completed"
            task_status[task_id]["message"] = "视频生成完成"
            task_status[task_id]["video_path"] = video_path
            task_status[task_id]["generation_time"] = generation_time
            
            logging.info(f"Rank {rank} - Task {task_id}: Video saved to {video_path}, generation time: {generation_time:.2f}s")
        
        # 清理显存
        if video is not None:
            del video
        torch.cuda.synchronize()
        
        # 分布式同步 - 确保所有进程完成
        if dist.is_initialized():
            dist.barrier()
            
    except Exception as e:
        logging.error(f"Rank {rank} - Task {task_id} failed: {str(e)}")
        if rank == 0:
            task_status[task_id]["status"] = "failed"
            task_status[task_id]["message"] = f"生成失败: {str(e)}"
    
    finally:
        if rank == 0:
            is_generating = False
        # 清理当前任务
        current_task = None

@app.on_event("startup")
async def startup_event():
    """服务启动时初始化模型"""
    global model_loaded
    
    rank = int(os.getenv("RANK", 0))
    if rank == 0:
        logging.info("FastAPI server startup event triggered on rank 0")
        # 主进程在startup事件中初始化模型
        init_model()
        logging.info("API Server started successfully!")
    else:
        # Worker进程不需要处理startup事件
        pass

@app.get("/")
async def root():
    """根路径"""
    return {
        "message": "Wan2.2 Text-to-Video API Server",
        "status": "running",
        "model_loaded": model_loaded
    }

@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "gpu_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
    }

@app.post("/generate", response_model=T2VResponse)
async def generate_video(request: T2VRequest, background_tasks: BackgroundTasks):
    """生成视频的API端点"""
    global wan_t2v_model, task_status, is_generating
    
    rank = int(os.getenv("RANK", 0))
    
    # 只有主进程处理API请求
    if rank != 0:
        raise HTTPException(status_code=503, detail="Only rank 0 can handle API requests")
    
    if wan_t2v_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if is_generating:
        raise HTTPException(status_code=429, detail="Another task is currently running")
    
    # 生成任务ID
    task_id = str(uuid.uuid4())
    
    # 初始化任务状态
    task_status[task_id] = {
        "status": "queued",
        "message": "任务已排队",
        "created_at": datetime.now(),
        "progress": 0,
        "total_steps": request.sample_steps,
        "video_path": None,
        "generation_time": None
    }
    
    # 设置生成状态
    is_generating = True
    
    # 将任务写入共享文件，通知所有worker进程
    write_task_to_file(task_id, request.dict())
    
    # 主进程也执行任务
    background_tasks.add_task(generate_video_task, task_id, request)
    
    return T2VResponse(
        task_id=task_id,
        status="queued",
        message="任务已提交，正在处理中..."
    )

@app.get("/status/{task_id}", response_model=T2VResponse)
async def get_task_status(task_id: str):
    """查询任务状态"""
    if task_id not in task_status:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    status = task_status[task_id]
    return T2VResponse(
        task_id=task_id,
        status=status["status"],
        message=status["message"],
        video_path=status["video_path"],
        generation_time=status["generation_time"]
    )

@app.get("/download/{task_id}")
async def download_video(task_id: str):
    """下载生成的视频"""
    if task_id not in task_status:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    status = task_status[task_id]
    if status["status"] != "completed":
        raise HTTPException(status_code=400, detail="视频尚未生成完成")
    
    video_path = status["video_path"]
    if not video_path or not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="视频文件不存在")
    
    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename=os.path.basename(video_path)
    )

@app.delete("/task/{task_id}")
async def delete_task(task_id: str):
    """删除任务和相关文件"""
    global cancelled_tasks
    
    if task_id not in task_status:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    status = task_status[task_id]
    
    # 如果任务正在处理中，标记为取消
    if status["status"] == "processing":
        cancelled_tasks.add(task_id)
        task_status[task_id]["status"] = "cancelled"
        task_status[task_id]["message"] = "任务已被取消"
    
    # 删除视频文件
    if status["video_path"] and os.path.exists(status["video_path"]):
        try:
            os.remove(status["video_path"])
            print(f"Deleted video file: {status['video_path']}")
        except Exception as e:
            print(f"Failed to delete video file: {e}")
    
    # 删除任务状态
    del task_status[task_id]
    
    # 从取消列表中移除（如果存在）
    cancelled_tasks.discard(task_id)
    
    return {"message": "任务已删除"}

@app.post("/cancel/{task_id}")
async def cancel_task(task_id: str):
    """取消正在运行的任务"""
    global cancelled_tasks
    
    if task_id not in task_status:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    status = task_status[task_id]["status"]
    
    if status == "completed":
        return {"message": "任务已完成，无法取消"}
    elif status == "failed":
        return {"message": "任务已失败，无法取消"}
    elif status == "cancelled":
        return {"message": "任务已被取消"}
    else:
        # 标记任务为取消
        cancelled_tasks.add(task_id)
        task_status[task_id]["status"] = "cancelled"
        task_status[task_id]["message"] = "任务已被取消"
        return {"message": "任务取消成功"}

@app.get("/tasks")
async def list_tasks():
    """列出所有任务"""
    return {
        "tasks": [
            {
                "task_id": task_id,
                "status": status["status"],
                "message": status["message"],
                "created_at": status["created_at"].isoformat() if hasattr(status["created_at"], 'isoformat') else status["created_at"],
                "progress": status.get("progress", 0),
                "total_steps": status.get("total_steps", 50),
                "has_video": status.get("video_path") is not None
            }
            for task_id, status in task_status.items()
        ]
    }

async def worker_task_loop():
    """Worker进程的任务处理循环"""
    rank = int(os.getenv("RANK", 0))
    logging.info(f"Rank {rank} - Starting worker task loop")
    
    while True:
        try:
            # 从共享文件检查是否有新任务
            task_data = read_task_from_file()
            
            if task_data is not None:
                task_id = task_data["task_id"]
                request_dict = task_data["request"]
                request = T2VRequest(**request_dict)
                
                logging.info(f"Rank {rank} - Received task {task_id}")
                
                # 执行任务
                await generate_video_task(task_id, request)
                logging.info(f"Rank {rank} - Completed task {task_id}")
            
            # 短暂休眠，避免过度占用CPU
            await asyncio.sleep(0.5)
            
        except Exception as e:
            logging.error(f"Rank {rank} - Worker task loop error: {str(e)}")
            await asyncio.sleep(1)  # 错误时稍长休眠

if __name__ == "__main__":
    init_logging()
    
    # 只有主进程启动FastAPI服务
    rank = int(os.getenv("RANK", 0))
    if rank == 0:
        logging.info("Starting FastAPI server on rank 0...")
        uvicorn.run(
            "api_server:app",
            host="0.0.0.0",
            port=8000,
            log_level="warning"  # 减少uvicorn日志输出
        )
    else:
        # 非主进程需要先初始化模型，然后启动任务处理循环
        init_model()
        logging.info(f"Worker process on rank {rank} starting task loop...")
        
        # 启动异步任务处理循环
        try:
            asyncio.run(worker_task_loop())
        except KeyboardInterrupt:
            logging.info(f"Worker process on rank {rank} shutting down...")
            if dist.is_initialized():
                dist.destroy_process_group()