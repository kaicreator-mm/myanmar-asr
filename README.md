# Myanmar-ASR

面向普通缅语及缅语歌唱的可训练、可部署 CTC ASR。独立于 Audio-KG 交付；Audio-KG 通过 provider 接口消费合格模型，不等待剪枝完成。

## 决策 ADR-001（2026-12-03）
主线：原生 omniASR_CTC_300M_v2 专项微调；原版 omniASR_CTC_1B_v2 为教师与质量上限对照。先验证原生300M，再做1B→300M蒸馏；仅在同数据、同评价、同预算下存在有意义的差距时启动物理剪枝。不得把稀疏掩码或语言过滤当成物理剪枝。所有参数目标均为候选，不是实测成绩。

### 研究依据
- [官方模型规格](https://github.com/facebookresearch/omnilingual-asr/blob/main/README.md)
- [编码器架构](https://github.com/facebookresearch/omnilingual-asr/blob/main/src/omnilingual_asr/models/README.md)：300M宽度1024、1B宽度1280；不能假定删层即可复现300M。
- [CTC微调配方](https://github.com/facebookresearch/omnilingual-asr/tree/main/workflows/recipes/wav2vec2/asr)：官方小模型语言专项微调有实证，非缅语歌唱结论；官方大规模训练配置非单V100证明。
- [PARP](https://people.csail.mit.edu/clai24/parp/)：目标语言子网络研究，非本项目的物理加速证据。
- [Structured pruning/distillation](https://arxiv.org/abs/2305.19549)：可借鉴的ASR研究，非Omni实测。
- 来源：[Audio-KG #156](https://github.com/kaicreator-mm/audio-kg/issues/156)、[#229](https://github.com/kaicreator-mm/audio-kg/issues/229)。

## 产品形态
共享缅语基础 CTC 模型 + 普通语音和歌唱的独立适配权重（LoRA可行性需实测，或独立checkpoint）；原混音及分离人声对照；保留缅文Unicode组合符号、数字、常见混合文本、blank及必要标点。原样转录和评分规范化分离。必须能够反传、保存重载、继续训练及部署。

## DAG
|任务|依赖|交付|
|---|---|---|
|G01|—|固定上游commit/模型/tokenizer/license；数据索引、训练权利、分组及评分合同|
|G02|G01|原生300M/1B普通缅语与歌唱匹配基准；V100 sm70 FP16/FP32训练冒烟、内存/吞吐|
|G03|G02|300M直接CTC微调（先冻结编码器部分层或可验证适配，再按需全参数）；普通缅语交付候选|
|G04|G03|1B教师伪标签/离线logits蒸馏；等预算对照；条件性物理剪枝|
|G05|G03,合格歌唱数据|歌唱专项适配；原混音/分离人声对照；普通语音回归|
|G06|G05,必要G04|独立留出集验收、可训练权重、推理provider与Audio-KG集成|

## 选择实验
同一训练/开发/独立测试集、同音频预处理及解码、记录训练音频时长和GPU小时，比较原版300M、原版1B、300M微调、300M蒸馏+微调。先冻结指标和预算再运行。CER（原文和明确NFC评分策略）、音节错误率、插入/遗漏/重复、无语音幻觉、混合语言、歌唱长音/伴唱、覆盖率/拒答、RTF、峰值显存、实际文件体积。按说话人/歌手/作品/专辑分组去重，训练与独立评价不重叠；Gold盲参考仅评价，Verified人工复听数据用于训练，Silver伪标签须保留来源/置信且不可当真值。#229已有11首不得用于本项目最终独立测试；未经许可不训练、不外传。
 
剪枝启动条件：300M微调及蒸馏仍不满足预先冻结质量/资源目标，且1B在相同目标域确有可复现优势；再做逐层、FFN、head敏感度及物理重建，先500M再300M，150M仅探索。保持输出映射、blank及解码；重建后检查实际dense矩阵、参数、训练/保存/重载；公平比较同等资源的原生300M。禁止只为尺寸目标牺牲核心质量。

## V100与工程
V100 16GB不原生支持BF16；优先验证FP32或FP16+动态loss scaling、短片段/动态batch、梯度累积、checkpointing和冻结层。先实测一步forward/backward/optimizer/save/reload，记录峰值及finite loss；不默认LoRA/fairseq2内核可用。教师与学生分阶段运行，离线缓存教师输出（严格数据/模型/时间轴绑定）。不占用他项目资源；共用neutral flock及实际资源检查。无需新持久租约。大文件留在授权本地/Drive，公开仓库仅代码、脱敏证据和索引。

## 目录计划
Git monorepo: packages/{model,training,distillation,pruning,inference,evaluation}, pipelines/{speech,singing}, datasets/manifests, experiments, docs, skills。按实际实现增加目录，不提前创建空模块。

状态：研究和路线决策，不是已完成训练/剪枝/数据准入。G01/G02先行；无GPU派发。
