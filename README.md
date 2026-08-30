# rhythmnest-count

一个无状态的音游窝人数统计服务。服务在每次 `GET /count` 时抓取监控快照，同一房间的多机位会合并到一次 DeepSeek 视觉请求，不同房间分别请求。

## 配置

生产环境通过环境变量配置。调试时也可将相同的键放在当前目录的 `.env.json5`；进程环境变量优先于该文件。完整示例见 `.env.json5.example`。

必填项：

- `DEEPSEEK_API_KEY`
- `RHYTHMNEST_ROOMS_JSON`：环境变量中使用 JSON5 字符串；`.env.json5` 中可以直接使用数组。每个房间的 `cameras` 是图片 URL 字符串数组。

可选项：

| 变量 | 默认值 |
| --- | --- |
| `RHYTHMNEST_HOST` | `0.0.0.0` |
| `RHYTHMNEST_PORT` | `8000` |
| `RHYTHMNEST_LOG_LEVEL` | `INFO` |
| `RHYTHMNEST_FETCH_TIMEOUT_SECONDS` | `30` |
| `RHYTHMNEST_MODEL_TIMEOUT_SECONDS` | `180` |
| `RHYTHMNEST_HEARTBEAT_INTERVAL_SECONDS` | `5` |
| `RHYTHMNEST_RETRIES` | `2` |
| `RHYTHMNEST_MAX_PARALLEL_ROOMS` | `4` |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` |
| `DEEPSEEK_MODEL` | `deepseek-v4-flash-vision-exp` |
| `DEEPSEEK_THINKING` | `enabled` |
| `DEEPSEEK_REASONING_EFFORT` | `low` |
| `DEEPSEEK_MAX_TOKENS` | `16384` |

每个房间会并发抓取其全部机位图片；该房间的抓图任务全部结束后便立即请求大模型，
无需等待其他房间。大模型请求并发数由 `RHYTHMNEST_MAX_PARALLEL_ROOMS` 限制。

`INFO` 日志会按房间输出 `image_fetch`、`model_queue`、`model_call` 各阶段的
`latency_ms` 和当时累计的 `total_latency_ms`，任务结束时还会输出状态及总延迟。

`.env.json5` 支持注释、尾随逗号、单引号和未加引号的对象键。它会被 Git 和 Nix 源码过滤器排除，不会进入构建产物。不要把真实密钥写入 `.env.json5.example`。

## 运行与检查

```console
nix develop
nix flake check
nix build .#default
nix run .#default
```

设置必填配置并启动后，请求：

```console
curl http://127.0.0.1:8000/count
```

响应类型为 `text/plain; charset=utf-8`，内容不使用 Markdown：

```text
一号房：当前约有8人（机位1抓取失败：图片获取超时）

二号房：错误：所有机位均不可用

三号房：当前约有10人
```

如果客户端或反向代理会因等待期间没有数据而断开，请改用：

```console
curl --no-buffer http://127.0.0.1:8000/count/stream
```

该端点每隔 `RHYTHMNEST_HEARTBEAT_INTERVAL_SECONDS` 秒发送一个空行作为心跳，
并在分析完成后输出相同的房间结果。由于 HTTP 状态码会在第一条心跳前确定，
流式端点始终返回 `200`，分析是否成功以正文中是否包含 `错误` 判断。

只支持直接返回 JPEG、PNG、GIF 或 WebP 的 HTTP/HTTPS 快照地址，不解析 RTSP、HLS、MP4 或 MJPEG 视频流。

## 许可证

本项目以 [GNU Affero General Public License v3.0](LICENSE) 发布。
