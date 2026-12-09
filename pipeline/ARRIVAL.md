# ShowRL 沙发来客样片

`run_arrival.py` 消费 [通用发现入口](discover.py) 输出的 `catalog.json`，以场景文件名和变体序号选择 `sofa_arrival` 任务。对已有资产的识别依赖集合与部件命名线索，再通过实际三角网格检查坐垫、地面支撑、障碍物和机位。两个人物坐在同一张沙发上，来者从可行区域走到交谈位置。渲染采用已求值的 Blender 几何、简化漫反射颜色和轻量人物代理（单色圆柱、球头和浅色朝向带）。

## 运行

按照 [主入口](../README.md) 准备工具与人物清单。使用 python -m showrl produce，传入场景名以及 --bank、--blender、--ffmpeg。--camera classic 输出 192 帧，--camera cinematic 输出 264 帧。--motion 可独立选择 approach_hold 或 approach_step。--variant 1 可使用另一条已登记的候选任务。--reuse-layout 接受已发布的同一场景与变体的三镜样本目录。

底层 pipeline/run_arrival.py 也可直接运行。它的 --reference-bank 现在接受清单文件、含 bank.json 的人物库目录或含 training_record.json 的已有样本目录。旧的散图目录需补充清单。--cinematic 启用五镜版本。

## 查看产物

- `previs.mp4` 为模型条件视频。三镜 8 秒、192 帧，五镜 11 秒、264 帧、768×432、24 fps。
- `review.mp4` 的左上是预演，右上是实例分色，左下显示人物框和遮挡箭头，右下为人物路线和机位。箭头指向被遮挡者。上方文字中的 `S3 > S2` 表示 S3 位于 S2 前面并遮住了其部分像素。
- `contact-sheet.jpg` 从上至下为预演、实例图、遮挡标注。另有 `walking-path.png` 和 `reference-bank.jpg`。预演只配有画面，合成对白作为 prompt 条件。
- `visible_id/000000.png` 等每帧一个 uint16 实例图。用 `registry.json` 里的整数 ID 取相等像素得到原始可见 mask。0 为背景。 `instance-colors.json` 只用于可视化。 `depth_mm/` 为 uint16 光轴深度，单位毫米，0 为无有效表面。
- `projected.npz` 保存焦点实体的独立二维投影。数组 `bits[frame, entity_index]` 可用 `np.unpackbits(bits, count=width*height).reshape(height,width)` 还原，实体索引在 `ids`。该文件不要求生成侧三维对应。
- `tracks.jsonl` 含世界米制轨迹、二维关键点、可见框、速度和显隐状态。 `occlusion.jsonl` 含逐帧有向遮挡计数，`events.json` 给出连续遮挡区间。 `camera.jsonl` 和 `timeline.json` 可复算屏幕投影与时间。
- `cross_shot_assets.json` 为跨镜比较登记了场景资产键和各镜可见帧。 `prompt.txt`、`references/` 和 `training_record.json` 共同提供训练输入。生成片资产匹配和外观评分在后续奖励工序消费这些标注。

运行 [validate_arrival.py](validate_arrival.py) 可复算可见/投影关系、遮挡归因、帧号、参考图哈希及二维投影。首版采用分层中的单一可走地面与 6 厘米栅格求解，并以刚体代理平移表达走停。具备不同高度的地面、复杂起坐、反射或透明遮挡时需要专用验证。

人物代理仿照 StageRecon 提交 9967745 的 head-cylinder，站立时为 1.70 米高，坐姿圆柱底贴坐垫。面朝方向由球面的浅色带显示。逐帧足部字段仍保留为规划锚点，可见性记为 not_rendered。

## 运镜与正反打版本

使用 --camera cinematic。可以配合 --reuse-layout 使用已验收的同场景座位、入场路径和建立机位，再搜索新机位。相机和人物轨迹按 24 fps 同步保存。五个镜头为固定全景、移动跟拍、来者近景、坐者反打近景、斜向推拉全景。

正反打从同侧搜索两台静态机位，要求主体头部可见并在镜头内有足够占比。跟拍和末镜用占据网格做逐帧相机净距检查，通过渲染预检后导出每帧相机内外参。来者在入场后停步、转向，末段根据地面空间尝试一次侧移。逐帧人物方位在 tracks.jsonl 的 facing_xy。shots.json 和 qc.json 登记各镜相机平移距离及正反打轴线侧别。
