# Conda 路径设置与注意事项

> 2026-11-15 核对本机用户配置：Anaconda 在 `D:\Anaconda`，环境目录为 `D:\Anaconda_envs`。这是一台机器的路径快照，换机按实际配置调整。
> 日常操作命令见 [个人笔记中的 conda 常用指令](../../../../00_个人笔记/conda常用指令.md)。
> 原先“默认创建到 C 盘”的记录已过时；本次只更新文档，没有改配置、迁移环境或安装软件。

## 一、环境存放路径的设置

### 核心配置项

用户级配置文件位于 `$env:USERPROFILE\.condarc`。本机已存在该文件，当前相关配置如下；其他机器先读取自身配置，不直接覆盖：

```yaml
envs_dirs:
  - D:\Anaconda_envs
pkgs_dirs:
  - D:\Anaconda_envs\_pkgs
  - D:\Anaconda\pkgs
```

需要调整目标机器配置时，可以在确认原有配置后添加所需目录。以下是修改命令示例，本次未执行：

```bash
conda config --add envs_dirs D:\Anaconda_envs
conda config --add pkgs_dirs D:\Anaconda_envs\_pkgs
```

### 关键规则

1. `envs_dirs` 决定命名环境的查找与创建位置；实际创建还受可写性、环境变量和命令行参数影响。需要精确指定位置时用 `--prefix`，不要只凭文档判断落点。
2. **base 环境的位置由安装目录决定**，改 `envs_dirs` 不影响 base。
3. `pkgs_dirs` 是包缓存，不是环境目录；两者分别配置。尽量放在空间充足的同一磁盘，便于使用硬链接；不要因此保证删除环境一定释放同等大小空间。
4. 用户配置、其他配置源、环境变量与命令行选项可能共同影响结果；检查实际生效值，不把某份配置文件等同于最终行为。

### 修改后如何验证

```bash
conda config --show envs_dirs pkgs_dirs
conda info
conda env list
```

这些是只读检查命令。需要试建环境时另按任务范围执行，不为核对文档自动创建、删除环境。

## 二、路径注意事项

### 目录选择

- 存放路径**不要含中文和空格**，避免莫名其妙的构建/激活问题。
- 可使用安装目录之外的独立环境目录，如 `D:\Anaconda_envs`；安装目录是否只读按现场权限判断，不由“全机安装”直接推断。
- `pkgs_dirs` 别省略：它是缓存大头，往往比环境本身还占空间，指到空间充足的盘。

### 本机状态与旧记录

- 2026-11-15：本机 `.condarc` 的 `envs_dirs` 已指向 `D:\Anaconda_envs`；`pkgs_dirs` 如上，不再把迁移前的 C 盘路径当作当前默认位置。
- 旧文档中的 `D:\anaconda_envs\envs`、`D:\anaconda_envs\pkgs` 不是本机当前配置路径。不要额外创建这两层旧目录。
- 目录里存在文件夹不等于存在有效 Conda 环境；缓存、迁移记录与清理目录不计作环境，用 `conda env list` 和实际解释器核对。
- 若迁移已有环境，使用 Conda 克隆并明确目标 `--prefix`；对比依赖、验证运行入口并更新解释器/内核后，再按授权处理旧环境。不要直接拖动文件夹，也不要复制一个不需要的 base 副本。

### 其他

- PyCharm / VSCode 中手动指定的解释器路径示例：
  `D:\Anaconda_envs\环境名\python.exe`
- 激活脚本报错时，先在 CMD 中执行一次 `conda init cmd.exe`（或对应 shell）重启终端。

官方参考：[自定义环境与包缓存位置](https://docs.conda.io/projects/conda/en/stable/user-guide/configuration/custom-env-and-pkg-locations.html)。具体项目若约定使用 Python 自带 `venv`，仍按项目约定，不因本机装了 Conda 就替换环境体系。
