#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wan2.2 I2V API 客户端示例
用于调用图生视频API服务
"""

import requests
import json
import time
import os
from pathlib import Path

# API服务器配置
API_BASE_URL = "http://47.107.226.104:32769"

def generate_video(prompt, image_path, **kwargs):
    """生成视频"""
    print(f"开始生成视频...")
    print(f"提示词: {prompt}")
    print(f"图像路径: {image_path}")
    
    # 检查图像文件是否存在
    if not os.path.exists(image_path):
        print(f"错误: 图像文件不存在: {image_path}")
        return None
    
    # 构建表单数据
    form_data = {
        "prompt": prompt,
        "size": kwargs.get("size", "1280*720"),
        "frame_num": kwargs.get("frame_num", 49),
        "sample_steps": kwargs.get("sample_steps", 40),
        "sample_shift": kwargs.get("sample_shift", 5.0),
        "sample_guide_scale": kwargs.get("sample_guide_scale", 3.5),
        "seed": kwargs.get("seed", -1),
        "sample_solver": kwargs.get("sample_solver", "unipc")
    }
    
    print(f"请求参数: {json.dumps(form_data, indent=2, ensure_ascii=False)}")
    
    # 准备文件上传
    with open(image_path, 'rb') as f:
        files = {'image': (os.path.basename(image_path), f, 'image/jpeg')}
        
        # 发送生成请求（使用multipart/form-data）
        response = requests.post(f"{API_BASE_URL}/generate", data=form_data, files=files)
    
    if response.status_code == 200:
        result = response.json()
        task_id = result["task_id"]
        print(f"任务已提交，任务ID: {task_id}")
        return task_id
    else:
        print(f"生成请求失败: {response.status_code} - {response.text}")
        return None

def check_status(task_id):
    """检查任务状态"""
    response = requests.get(f"{API_BASE_URL}/status/{task_id}")
    
    if response.status_code == 200:
        return response.json()
    else:
        print(f"状态查询失败: {response.status_code} - {response.text}")
        return None

def download_video(task_id, output_dir="./downloads"):
    """下载生成的视频"""
    print(f"下载视频，任务ID: {task_id}")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    response = requests.get(f"{API_BASE_URL}/download/{task_id}")
    
    if response.status_code == 200:
        # 从响应头获取文件名
        content_disposition = response.headers.get('content-disposition', '')
        if 'filename=' in content_disposition:
            filename = content_disposition.split('filename=')[1].strip('"')
        else:
            filename = f"video_{task_id}.mp4"
        
        output_path = os.path.join(output_dir, filename)
        
        with open(output_path, 'wb') as f:
            f.write(response.content)
        
        print(f"视频已下载到: {output_path}")
        return output_path
    else:
        print(f"下载失败: {response.status_code} - {response.text}")
        return None

def wait_for_completion(task_id, check_interval=10):
    """等待任务完成"""
    print(f"等待任务完成，任务ID: {task_id}")
    
    while True:
        status = check_status(task_id)
        if not status:
            print("状态查询失败")
            return False
        
        print(f"当前状态: {status['status']} - {status['message']}")
        
        if status['status'] == 'completed':
            print(f"任务完成！生成时间: {status.get('generation_time', 'N/A')}秒")
            return True
        elif status['status'] == 'failed':
            print(f"任务失败: {status['message']}")
            return False
        elif status['status'] == 'cancelled':
            print("任务已被取消")
            return False
        
        # 等待一段时间后再次检查
        time.sleep(check_interval)

def main():
    """主函数"""
    print("=== Wan2.2 I2V API 客户端示例 ===")
    
    # 配置参数
    image_path = "example_image.jpg"  # 输入图像路径
    prompt = "猫咪跑下了床"     # 提示词
    
    # 生成参数
    generation_params = {
        "size": "1280*720",           # 视频尺寸
        "frame_num": 17,              # 帧数 (4n+1)
        "sample_steps": 40,           # 采样步数
        "sample_shift": 5.0,          # 采样偏移
        "sample_guide_scale": 3.5,    # 引导尺度
        "seed": -1,                   # 随机种子 (-1表示随机)
        "sample_solver": "unipc"      # 采样器
    }
    
    try:
        # 步骤1: 生成视频（直接上传图片）
        task_id = generate_video(prompt, image_path, **generation_params)
        if not task_id:
            return
        
        # 步骤2: 等待完成
        if wait_for_completion(task_id):
            # 步骤3: 下载视频
            video_path = download_video(task_id)
            if video_path:
                print(f"\n✅ 成功！视频已生成并下载到: {video_path}")
            else:
                print("\n❌ 下载失败")
        else:
            print("\n❌ 生成失败")
    
    except KeyboardInterrupt:
        print("\n用户中断操作")
    except Exception as e:
        print(f"\n发生错误: {e}")

if __name__ == "__main__":
    main()