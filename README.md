# rhythmnest-count

一个无状态的音游窝人数统计服务。服务在每次 `GET /count` 时可同时调用阿里云人体计数和 DeepSeek 视觉模型；两种能力可以单独使用，也可以一起使用。

## 配置

生产环境通过环境变量配置。调试时也可将相同的键放在当前目录的 `.env.json5`；进程环境变量优先于该文件。完整示例见 `.env.json5.example`。

至少配置以下一组凭据，否则程序会在启动时报告配置错误并退出：

- DeepSeek：`DEEPSEEK_API_KEY`。配置该密钥时还必须配置 `RHYTHMNEST_ROOMS_JSON`；每项包含 `name`、`prompt` 和图片 URL 数组 `cameras`。
- 阿里云人体计数：`ALIBABA_CLOUD_ACCESS_KEY_ID` 和 `ALIBABA_CLOUD_ACCESS_KEY_SECRET`。阿里云官方所称 AccessKey 是这两个值组成的一对凭据，二者必须同时配置；配置后还必须提供 `RHYTHMNEST_BODY_COUNT_TARGETS_JSON`，每项包含 `name` 和单个 `url`。

上述两个 `*_JSON` 配置在环境变量中使用 JSON5 字符串，在 `.env.json5` 中可以直接使用数组。只配置一类凭据时，响应不会显示另一类的标题或结果。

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
| `RHYTHMNEST_BODY_COUNT_TIMEOUT_SECONDS` | `30` |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` |
| `DEEPSEEK_MODEL` | `deepseek-v4-flash-vision-exp` |
| `DEEPSEEK_THINKING` | `enabled` |
| `DEEPSEEK_REASONING_EFFORT` | `low` |
| `DEEPSEEK_MAX_TOKENS` | `16384` |
| `ALIBABA_CLOUD_FACEBODY_ENDPOINT` | `https://facebody.cn-shanghai.aliyuncs.com` |

每次分析会先按规范化后的 URL 去重。DeepSeek 使用的所有快照 URL 只抓取一次，
再将结果复用到引用它的房间；阿里云配置中重复的 URL 也只调用一次，结果会复用到各个名称。
所有唯一 URL 并发处理，阿里云人体计数和 DeepSeek 整条处理链也会同时启动。
同一房间的多张快照会合并到一次 DeepSeek 请求，不同房间分别请求；大模型请求并发数由
`RHYTHMNEST_MAX_PARALLEL_ROOMS` 限制。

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
人体计数：
里屋：2，外屋：4

大模型输出：
里屋：当前约有2人
外屋：当前约有4人
```

如果客户端或反向代理会因等待期间没有数据而断开，请改用：

```console
curl --no-buffer http://127.0.0.1:8000/count/stream
```

该端点每隔 `RHYTHMNEST_HEARTBEAT_INTERVAL_SECONDS` 秒发送一个空行作为心跳，
并在分析完成后输出相同的房间结果。由于 HTTP 状态码会在第一条心跳前确定，
流式端点始终返回 `200`，分析是否成功以正文中是否包含 `错误` 判断。

DeepSeek 快照抓取只支持直接返回 JPEG、PNG、GIF 或 WebP 的 HTTP/HTTPS 地址，不解析 RTSP、HLS、MP4 或 MJPEG 视频流。阿里云人体计数目标遵循官方接口限制：JPEG/JPG/BMP/PNG、不超过 3 MB，且 URL 不含中文字符。

## 许可证

本项目以 [GNU Affero General Public License v3.0](LICENSE) 发布。
