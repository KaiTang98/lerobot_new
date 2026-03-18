# 基于Lerobot的布料操作开发

## 项目背景
现有仓库中包含了几个重要文件夹，分别是...


---
1. 仔细阅读/docs/和/.github/文件夹中的描述文件，然后深度理解我这个项目，主动去阅读不了解的代码（尤其是理解src里的robot teleoperator camera lerobot_config, datasets, model等模块，了解他们是怎么有机结合的。），然后完成这个文件上面的项目背景 section里的表述。
/src/是我们一般coding的地方，mesh_detection/是我目前用来测试开发的地方，仔细阅读mesh_detection文件夹。external/文件夹包含submodule，是我的别的文件，我们不对里面的文件夹做操作，可以写类似sam2_api.py的文件。
2. 在docs里创建一个叫architecture的文件，用中文写清楚整个项目的功能架构。包含系统概览，各个模块的功能，如何调用，代码规范等等。这个文件将在日后每次和agent修改代码前作为输入，所以需要详细，清楚的表述，方便之后遇到问题能很快的定位到。不要着急，仔细仔细的阅读和整理。
3. 在 `README_new.md`里整理目前已有的功能的命令行代码。
4. 更新.github/copilot-instructions.md