# Myanmar-ASR

面向普通缅语及缅语歌唱的可训练、可部署 CTC ASR。独立于 Audio-KG 交付；Audio-KG 通过 provider 接口消费合格模型，不等待剪枝完成。

## 决策 ADR-002（2026-12-03，取代 ADR-001 的路线优先级）
Owner 澄清：1B 剪枝的核心目的为去除目标域不必要的能力/冗余结构、降低实际内存和计算量、方便独立部署，而不只是提升缅语准确率。
主线 A：以 omniASR_CTC_1B_v2 为起点，缅语目标域敏感度分析、物理结构化剪枝、恢复性微调及部署验证。主线 B（低成本对照）：原生 omniASR_CTC_300M_v2 专项微调，必要时1B教师蒸馏。两线共同决定质量/内存/延迟 Pareto 前沿；不再以300M识别不足为启动剪枝的前置条件。最终部署选择满足目标质量的最低资源候选，不预设剪枝必胜。非目标语言能力可退化，不要求保持，但不假定语言与 Dense 编码器参数一一对应；保留共享声学表征及缅语所需混合字符。稀疏掩码、词表过滤、量化不能冒充物理剪枝。参数档位均为研究目标，非实测成绩。

### 研究依据
- [官方模型规格](https://github.com/facebookresearch/omnilingual-asr/blob/main/README.md)
- [编码器架构](https://github.com/facebookresearch/omnilingual-asr/blob/main/src/omnilingual_asr/models/README.md)：300M宽度1024、1B宽度1280；不能假定删层即可复现300M。
- [CTC微调配方](https://github.com/facebookresearch/omnilingual-asr/tree/main/workflows/recipes/wav2vec2/asr)：官方小模型语言专项微调有实证，非缅语歌唱结论；官方大规模训练配置非单V100证明。
- [PARP](https://people.csail.mit.edu/clai24/parp/)：目标语言子网络研究，非本项目的物理加速证据。
- [Structured pruning/distillation](https://arxiv.org/abs/2305.19549)：可借鉴的ASR研究，非Omni实测。
- [Wav2Vec2/HuBERT结构化剪枝](https://arxiv.org/abs/2302.14132)、[任务无关结构化剪枝](https://arxiv.org/abs/2306.01385)：共享编码器压缩与敏感度研究依据，不代表缅语效果。
- 来源：[Audio-KG #156](https://github.com/kaicreator-mm/audio-kg/issues/156)、[#229](https://github.com/kaicreator-mm/audio-kg/issues/229)。

## 产品形态
共享缅语基础 CTC 模型 + 普通语音和歌唱的独立适配权重（LoRA可行性需实测，或独立checkpoint）；原混音及分离人声对照；保留缅文Unicode组合符号、数字、常见混合文本、blank及必要标点。原样转录和评分规范化分离。必须能够反传、保存重载、继续训练及部署。

## DAG
|任务|依赖|交付|
|---|---|---|
|G01|—|固定上游commit/模型/tokenizer/license；数据索引、训练权利、分组及评分合同|
|G02|G01|原生300M/1B普通缅语与歌唱匹配基准；V100 sm70 FP16/FP32训练冒烟、内存/吞吐|
|G03A|G02|1B目标域校准、逐层/FFN/head敏感度与硬件代价分析；先遮罩诊断再真实重建500M/300M候选|
|G03B|G02|原生300M直接CTC微调（冻结部分层或适配）；同数据低成本对照|
|G04|G03A/G03B|恢复性微调、离线教师蒸馏、同预算比较；有收益再探索150M/100M|
|G05|G04,合格歌唱数据|对合格轻量候选做歌唱专项适配；普通语音回归|
|G06|G05|独立留出集验收、物理小模型与独立运行时包、部署测量、推理provider与Audio-KG集成|

## 选择实验
同一训练/开发/独立测试集、同音频预处理及解码、记录训练音频时长和GPU小时，比较原版300M、原版1B、300M微调、300M蒸馏+微调、1B物理剪枝500M/300M及其恢复微调版本。先冻结指标和预算再运行。CER（原文和明确NFC评分策略）、音节错误率、插入/遗漏/重复、无语音幻觉、混合语言、歌唱长音/伴唱、覆盖率/拒答、RTF、峰值显存、实际文件体积。按说话人/歌手/作品/专辑分组去重，训练与独立评价不重叠；Gold盲参考仅评价，Verified人工复听数据用于训练，Silver伪标签须保留来源/置信且不可当真值。#229已有11首不得用于本项目最终独立测试；未经许可不训练、不外传。
 
### 部署导向的物理剪枝合同
1. 优先CTC词表行裁剪（检查缅文字符/组合符号、blank、unknown、数字、常见混合文本及所有映射），仅占编码器小部分参数，不期待单独大幅提速。
2. 逐层消融、FFN中间维度（配对矩阵）、Attention内部head维度（Q/K/V与输出投影协同）是优先结构；残差hidden全局宽度需要同步Norm、残差、位置及投影等，晚于基础实验；声学前端谨慎保留。
3. 目标域普通语音和歌唱分别校准，记录激活/梯度/消融敏感度与实际内核代价，组合删除后重新测量，不凭低激活或单次消融断言某结构是非缅语功能。保留硬件友好的对齐维度，确认实际计算图缩减及原教师不再是推理依赖。
4. 先500M再300M，150M/100M按边际收益探索；不要求按固定层数比例删除。恢复性微调、蒸馏及量化独立评价；同精度对比，另做可选INT8/INT4实测（不默认内核支持）。
5. 交付真实较小dense权重、结构配置、tokenizer/映射、训练和推理加载接口。检查参数量、实际文件体积、峰值RSS/显存（含运行时）、MAC/FLOPs估算、CPU/GPU RTF、首段延迟、吞吐及冷启动。统一硬件、线程、batch、音频长度、精度及解码；热/冷测试分开。至少验证CPU及V100；移动/低内存部署资格在目标设备实测后声明。记录训练成本。只要满足预冻结语音与歌唱质量边界，资源优势可独立支持剪枝路径，即使300M微调也满足质量。
6. 阶段退出：在质量合格前提下选实测部署代价最优者；若原生300M或其蒸馏版本更好，允许作为产品交付，同时保留剪枝实验成果。无预设加速比或质量不降承诺。

## V100与工程
V100 16GB不原生支持BF16；优先验证FP32或FP16+动态loss scaling、短片段/动态batch、梯度累积、checkpointing和冻结层。先实测一步forward/backward/optimizer/save/reload，记录峰值及finite loss；不默认LoRA/fairseq2内核可用。教师与学生分阶段运行，离线缓存教师输出（严格数据/模型/时间轴绑定）。不占用他项目资源；共用neutral flock及实际资源检查。无需新持久租约。大文件留在授权本地/Drive，公开仓库仅代码、脱敏证据和索引。

## 目录计划
Git monorepo: packages/{model,training,distillation,pruning,inference,evaluation}, pipelines/{speech,singing}, datasets/manifests, experiments, docs, skills。按实际实现增加目录，不提前创建空模块。

状态：研究和路线决策，不是已完成训练/剪枝/数据准入。G01/G02先行；无GPU派发。
