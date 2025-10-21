# Wan2.2 API 更新文档

## 新增功能

### 1. 任务取消功能

#### 新增接口

**取消任务**
- **URL**: `/cancel/{task_id}`
- **方法**: POST
- **描述**: 取消正在运行的视频生成任务
- **参数**:
  - `task_id` (路径参数): 要取消的任务ID

**响应示例**:
```json
{
  "message": "Task cancelled successfully",
  "task_id": "abc123"
}
```

**错误响应**:
```json
{
  "detail": "Task not found"
}
```

#### 修改的接口

**删除任务 (DELETE /task/{task_id})**
- 现在支持取消正在运行的任务
- 如果任务正在处理中，会先标记为已取消，然后删除相关文件

### 2. 任务取消机制

#### 工作原理
1. **取消标记**: 系统维护一个 `cancelled_tasks` 集合来跟踪被取消的任务
2. **定期检查**: 在视频生成过程中定期检查任务是否被取消
3. **优雅停止**: 如果检测到任务被取消，会更新任务状态并停止处理

#### 检查点
- 任务开始时检查是否已被取消
- 在进度回调函数中检查取消状态
- 每10%进度更新时检查一次

### 3. 日志优化

#### 减少的日志输出
1. **移除文件日志**: 不再生成 `api_server.log` 文件
2. **提升日志级别**: 从 `INFO` 提升到 `WARNING`
3. **减少进度输出**: 只在关键进度点输出信息
4. **降低服务器日志**: uvicorn 日志级别设为 `warning`

#### 优化效果
- 大幅减少磁盘空间占用
- 降低I/O开销
- 保留关键错误和警告信息
- 控制台输出更简洁

## 使用示例

### 取消任务
```bash
# 取消正在运行的任务
curl -X POST "http://localhost:8000/cancel/your_task_id"
```

### Python 客户端示例
```python
import requests

# 取消任务
def cancel_task(task_id):
    response = requests.post(f"http://localhost:8000/cancel/{task_id}")
    if response.status_code == 200:
        print(f"Task {task_id} cancelled successfully")
    else:
        print(f"Failed to cancel task: {response.json()}")

# 使用示例
cancel_task("your_task_id")
```

## 注意事项

1. **取消时机**: 任务取消后可能需要几秒钟才能完全停止，取决于当前处理阶段
2. **资源清理**: 取消的任务会自动清理相关资源和临时文件
3. **状态更新**: 被取消的任务状态会更新为 "cancelled"
4. **日志查看**: 如需详细日志，可以临时修改日志级别或查看控制台输出

## 兼容性

- 所有现有API接口保持向后兼容
- 新增的取消功能不影响现有客户端
- 日志优化对API功能无影响