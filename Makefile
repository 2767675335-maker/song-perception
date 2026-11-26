PYTHON ?= python
PROJECT_ROOT := $(CURDIR)
TOOLS_DIR := $(PROJECT_ROOT)/tools
SCRIPTS_DIR := $(PROJECT_ROOT)/scripts
OUTPUTS_DIR := $(PROJECT_ROOT)/outputs

.PHONY: help init clean-dataset split-dataset convert-kitti check-kitti visualize-sample setup-openpcdet print-openpcdet-clone train-dry train eval-dry eval check-tools summarize-logs export-report export-tables export-figures export-outline thesis-bundle

help:
	@echo "Song project shortcuts"
	@echo ""
	@echo "  make init               - 初始化项目目录"
	@echo "  make clean-dataset      - 运行数据清洗脚本"
	@echo "  make split-dataset      - 划分 train/val/test"
	@echo "  make convert-kitti      - 转换到 KITTI 目录结构"
	@echo "  make check-kitti        - 检查 KITTI 数据完整性"
	@echo "  make visualize-sample   - 可视化默认样本 000000"
	@echo "  make setup-openpcdet   - 生成 OpenPCDet 桥接配置并挂载数据目录"
	@echo "  make print-openpcdet-clone - 显示本机拉取 OpenPCDet 的命令"
	@echo "  make train-dry          - 训练 dry run"
	@echo "  make train              - 执行训练命令"
	@echo "  make eval-dry           - 评估 dry run"
	@echo "  make eval               - 执行评估命令"
	@echo "  make check-tools        - 检查主要脚本帮助页"
	@echo "  make summarize-logs     - 汇总训练日志"
	@echo "  make export-report      - 导出实验报告"
	@echo "  make export-tables      - 导出论文实验表格"
	@echo "  make export-figures     - 导出论文插图清单"
	@echo "  make export-outline     - 导出论文目录模板"
	@echo "  make thesis-bundle      - 一键导出全部论文材料"

init:
	$(PYTHON) init_project.py

clean-dataset:
	$(PYTHON) $(TOOLS_DIR)/prepare_dataset/clean_dataset.py

split-dataset:
	$(PYTHON) $(TOOLS_DIR)/prepare_dataset/split_dataset.py

convert-kitti:
	$(PYTHON) $(TOOLS_DIR)/prepare_dataset/convert_to_kitti.py

check-kitti:
	$(PYTHON) $(TOOLS_DIR)/check_kitti_dataset.py --split train

visualize-sample:
	$(PYTHON) $(TOOLS_DIR)/visualize_kitti_sample.py 000000

setup-openpcdet:
	$(PYTHON) $(TOOLS_DIR)/setup_openpcdet.py

print-openpcdet-clone:
	@echo "cd $(PROJECT_ROOT) && bash external/get_openpcdet.sh"

train-dry:
	bash $(SCRIPTS_DIR)/run_train.sh --dry-run

train:
	bash $(SCRIPTS_DIR)/run_train.sh --execute

eval-dry:
	bash $(SCRIPTS_DIR)/run_eval.sh --dry-run

eval:
	bash $(SCRIPTS_DIR)/run_eval.sh --execute

check-tools:
	$(PYTHON) $(TOOLS_DIR)/check_kitti_dataset.py --help
	$(PYTHON) $(TOOLS_DIR)/visualize_kitti_sample.py --help
	$(PYTHON) $(TOOLS_DIR)/summarize_training_logs.py --help
	$(PYTHON) $(TOOLS_DIR)/export_experiment_report.py --help
	$(PYTHON) $(TOOLS_DIR)/export_paper_tables.py --help
	$(PYTHON) $(TOOLS_DIR)/export_paper_figures.py --help
	$(PYTHON) $(TOOLS_DIR)/export_thesis_outline.py --help
	$(PYTHON) $(TOOLS_DIR)/export_all_thesis_materials.py --help
	$(PYTHON) $(TOOLS_DIR)/setup_openpcdet.py --help

summarize-logs:
	$(PYTHON) $(TOOLS_DIR)/summarize_training_logs.py

export-report:
	$(PYTHON) $(TOOLS_DIR)/export_experiment_report.py

export-tables:
	$(PYTHON) $(TOOLS_DIR)/export_paper_tables.py

export-figures:
	$(PYTHON) $(TOOLS_DIR)/export_paper_figures.py

export-outline:
	$(PYTHON) $(TOOLS_DIR)/export_thesis_outline.py

thesis-bundle:
	$(PYTHON) $(TOOLS_DIR)/export_all_thesis_materials.py
