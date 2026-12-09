# ShowRL

将室内 Blender 场景转换成多镜头预演、人物参考图、推理 caption 和逐帧 RL 监督。可以在没有实拍 GT 的情况下生产训练条件。项目提供 Python 接口和命令行入口，推理服务独立部署。

## 五类接口

| 库 | Python 接口 | 返回内容 |
| --- | --- | --- |
| 场景 | `discover(blender)`、`scenes()` | 递归检查 .blend，按文件名列出版本、语义线索、可搜索的变体和失败原因 |
| 运镜 | `CAMERAS`、`camera_path(sample, shot=2)` | 镜头方案及逐帧位置、目标、焦距、K、世界到相机矩阵 |
| 动线 | `MOTIONS`、`motion_path(sample, subject=3)` | 角色动作方案及逐帧世界坐标、屏幕坐标、速度、姿态、显隐 |
| 人物参考 | `references(bank)`、`cast(bank, identities=None, seed=None)` | 身份、图像、描述、SHA-256 和有序角色绑定 |
| Caption | `caption(sample)`、`request(sample, model=...)`、`export(samples, output, model=...)` | 六段英文 prompt、单条 H3 Ref2VA 请求、批量 JSONL 索引 |

`produce()` 将场景、运镜、动线和选角组合为一个样本，返回样本目录。场景检测通过仅表示可以搜索锚点。当前可渲染的故事是 `sofa_arrival`，两人坐在同一沙发，第三人走近交谈。运行 `python -m showrl libraries` 可区分已实现和规划中的模板。

| 可独立选择的参数 | 行为 |
| --- | --- |
| `classic` | 8 秒，固定全景、来者中景、回到全景 |
| `cinematic` | 11 秒，建立镜头、跟拍、来者近景、坐者反打近景、斜向推近或拉远 |
| `approach_hold` | 走到交谈位，停留 |
| `approach_step` | 到达后尝试再迈一步，净空不足时停留。caption 根据实际位移描述结果 |

## 本地运行

使用数据盘上的 Python 3.11 或 3.12 环境，在仓库根目录运行。查询库、读取轨迹和导出已有样本只用 Python 标准库。新场景检查需要 Blender，完整渲染还需 requirements.txt 和支持 H.264 的 FFmpeg。Windows 示例使用 PowerShell，工具路径按安装位置修改。

```powershell
Set-Location D:\ShowRL
. .\env.ps1
# 使用数据盘上的 Python 创建独立环境，已有兼容环境可跳过安装
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

$blender = 'D:\Blender\blender-5.2.3-windows-x64\blender.exe'
$ffmpeg = 'D:\tools\ffmpeg.exe'
python -m showrl libraries
python -m showrl discover --blender $blender
python -m showrl scenes
python -m showrl references references
```

把自己的 .blend 放进 `scene/`。将 [bank.json 示例](examples/bank.json) 复制到 `references/bank.json`，替换为授权图片的相对路径、身份 ID 和英文描述。每人一个条目，支持 PNG、JPEG、WebP，可加 `sha256` 固定内容。也可直接用已有样本目录作为人物库。只放散图无法推断身份与描述。数据、缓存和媒体默认留在本地。

```powershell
$scene = 'scene_18_furnished-v2_arch-02_GPT.blend'
$sample = python -m showrl produce $scene --bank references --camera cinematic --motion approach_step --cast alex kai sam --blender $blender --ffmpeg $ffmpeg | ConvertFrom-Json
python -m pipeline.validate_arrival $sample
python -m showrl caption $sample
python -m showrl camera-path $sample --shot 2
python -m showrl motion-path $sample --subject 3 --shot 2
python -m showrl request $sample --model MiniMaxAI/MiniMax-H3
python -m showrl export $sample -o runs/captions/index.jsonl --model MiniMaxAI/MiniMax-H3
```

FFmpeg 缺少 libx264 时，可在支持硬件编码的 Windows 环境加 `--codec h264_mf`。默认按清单顺序选前三位，也可用 `--cast-seed 123` 无放回抽取。需要复用座位与入场路线时加 `--reuse-layout <同一场景及变体的三镜样本目录>`。新场景或修改场景后先运行 discover。全局参数 `--data` 放在子命令前，指定包含 scene、runs、runtime 的数据根目录。

## 批量生产与推理

```python
from pathlib import Path
import showrl

samples = []
for item in showrl.scenes():
    if 0 not in item["variants"] or not item["hints"].get("sofa"):
        continue
    for camera, motion in [("classic", "approach_hold"), ("cinematic", "approach_step")]:
        try:
            sample = showrl.produce(item["file"], bank="references", camera=camera,
                                    motion=motion, cast_seed=123, blender="/opt/blender/blender",
                                    ffmpeg="/usr/bin/ffmpeg")
        except ValueError as exc:
            print(item["file"], camera, motion, exc)
            continue
        samples.append(sample)

if samples:
    showrl.export(samples, Path("runs/captions/index.jsonl"), model="MiniMaxAI/MiniMax-H3",
                  server_root="/data/showrl/arrival")
```

每行包含场景版本、样本目录名、变体、镜头、选角、视频哈希和 `request`。推理客户端只发送该行的 `request` 对象。将 model 改为服务实际返回的模型 ID。默认使用本机绝对 file URI。远端推理时，先让服务端能读取样本下的 previs.mp4 和 references，再用 `--server-root` 指向这些样本的父目录。单条 request 的 `--media-root` 指向具体样本目录。导出只改 URI，不传输文件，不发起推理。服务端还需支持对应时长和本地 file URI。

### Caption 从何而来

1. 座位、可达路径、障碍与镜头搜索决定实际画面。可在同名 .showrl.json 内用 `caption_setting` 填写英文场景短语，例如 `a sunlit apartment living room`。缺省使用通用室内描述。家具描述取自至少 5 帧可见面积达到 400 像素的焦点资产。
2. 按首镜骨盆投影确定左右位置和来者移动方向。人物在任一帧可见面积达到 28 像素即登记该镜出场。用遮挡事件识别来者经过谁的前方，用末镜首尾根节点位移判断是否迈步。五镜推拉方向取自实际镜头记录。
3. 每个 Subject 与同号 Picture 一一绑定。身份描述来自人物清单，台词和音效是模板创作。时间由切点和帧率计算。输出沿用 subject_definitions、summary、retention_analysis、detailed_description、overall_soundscape、non_diegetic_music 六段结构。
4. 导出会从轨迹重新编译 prompt，保留原样本文件。旧样本未记载动线参数时索引标记为 legacy。校验三位身份、图片哈希、时长记录和文件存在性。条件按预演视频、Picture 1、2、3 排列。监督数据不会混入推理条件。

## 测试与扩展

`python -B -m unittest discover -s tests -v` 运行接口测试。真实渲染后另跑逐帧验证器。详见 [生产规范](pipeline/STANDARD.md)、[产物与验证](pipeline/ARRIVAL.md) 和 [初期设计](planning/ShowRL-camera-plan.md)。人物使用轻量圆柱代理，导航限单层地面。跨镜物体使用稳定实例 ID 和可见帧支持同一生成片内部的外观比较，生成侧分割与奖励模型另行接入。

新增真实动作和镜头需同步修改 [方案注册](showrl/libraries.py)、[动作和镜头求解](pipeline/cinematography.py)、[执行器](pipeline/run_arrival.py) 与 [事实到 caption 的规则](showrl/captions.py)，并补充时间轴、显隐与推理绑定测试。只改生产模板 JSON 会新增候选任务，不会自动实现求解器。
