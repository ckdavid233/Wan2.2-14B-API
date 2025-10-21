#!/usr/bin/env python3
"""
简单的Wan2.2视频生成客户端示例
"""

import requests
import time
import json

# 配置
API_BASE_URL = "http://47.107.226.104:32768"

def generate_video_simple():
    """简单的视频生成示例"""
    
    # 1. 发起生成请求
    print("🚀 发起视频生成请求...")
    
    generate_url = f"{API_BASE_URL}/generate"
    data = {
        "prompt": "A beauty is laying on the beach, enjoying the smooth sea wind and sun shine. She is shaking the cup on her right hand while sparkling water spurts out of it.",
        "size": "1280x720",
        "frame_num": 17
    }
    
    response = requests.post(generate_url, json=data)
    
    if response.status_code != 200:
        print(f"❌ 请求失败: {response.text}")
        return
    
    result = response.json()
    task_id = result["task_id"]
    print(f"✅ 任务提交成功，任务ID: {task_id}")
    
    # 2. 轮询任务状态
    print("⏳ 等待任务完成...")
    
    status_url = f"{API_BASE_URL}/status/{task_id}"
    
    while True:
        response = requests.get(status_url)
        
        if response.status_code != 200:
            print(f"❌ 查询状态失败: {response.text}")
            return
        
        status_info = response.json()
        status = status_info["status"]
        
        print(f"📊 当前状态: {status}")
        
        if status == "completed":
            print("🎉 任务完成！")
            break
        elif status == "failed":
            print(f"❌ 任务失败: {status_info.get('message', '')}")
            return
        
        time.sleep(10)  # 等待10秒后再次检查
    
    # 3. 下载视频
    print("📥 开始下载视频...")
    
    download_url = f"{API_BASE_URL}/download/{task_id}"
    response = requests.get(download_url)
    
    if response.status_code != 200:
        print(f"❌ 下载失败: {response.text}")
        return
    
    # 保存视频文件
    filename = f"beach_beauty_{task_id}.mp4"
    with open(filename, 'wb') as f:
        f.write(response.content)
    
    print(f"✅ 视频已保存为: {filename}")
    print(f"📊 文件大小: {len(response.content)} bytes")


def check_server_status():
    """检查服务器状态"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            print("✅ 服务器运行正常")
            return True
        else:
            print(f"⚠️ 服务器响应异常: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ 无法连接到服务器: {e}")
        return False


def list_all_tasks():
    """列出所有任务"""
    try:
        response = requests.get(f"{API_BASE_URL}/tasks")
        if response.status_code == 200:
            tasks = response.json()["tasks"]
            print(f"📋 共有 {len(tasks)} 个任务:")
            for task in tasks:
                print(f"  - {task['task_id']}: {task['status']}")
        else:
            print(f"❌ 获取任务列表失败: {response.text}")
    except Exception as e:
        print(f"❌ 请求失败: {e}")


if __name__ == "__main__":
    print("🎬 Wan2.2 视频生成客户端")
    print("=" * 50)
    
    # 检查服务器状态
    if not check_server_status():
        exit(1)
    
    # 列出现有任务
    list_all_tasks()
    
    print("\n开始生成视频...")
    generate_video_simple()