import os
import sys
import logging
import numpy as np
import pandas as pd
from typing import Dict, Union, List, Optional

import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from transformers import (
    set_seed,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

logging.basicConfig(
    format="%(asctime)s %(levelname)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# 读取 IMDB TSV，训练文件含列：id, sentiment, review,测试文件含列：id, review,并完成基础处理
def load_imdb_frames(
    train_tsv: str = "./labeledTrainData.tsv",
    test_tsv: str = "./testData.tsv",
) -> tuple[pd.DataFrame, pd.DataFrame]:

    if not os.path.exists(train_tsv):
        raise FileNotFoundError(f"未找到训练文件: {train_tsv}")
    if not os.path.exists(test_tsv):
        raise FileNotFoundError(f"未找到测试文件: {test_tsv}")

    train_df = pd.read_csv(train_tsv, delimiter="\t", quoting=3)
    test_df = pd.read_csv(test_tsv, delimiter="\t", quoting=3)

    # 简单健壮性检查
    for col in ["review", "sentiment"]:
        if col not in train_df.columns:
            raise ValueError(f"训练数据缺少列: {col}")
    if "review" not in test_df.columns:
        raise ValueError("测试数据缺少列: review")

    # 只保留用得到的列，避免携带无关数据
    train_df = train_df[["review", "sentiment"]].rename(columns={"sentiment": "label"})
    test_df = test_df[["id", "review"]]

    return train_df, test_df



# 自定义 Dataset（适配 Trainer）
class TextClsDataset(Dataset):
    def __init__(
        self,
        texts: List[str],
        labels: Optional[List[int]],
        tokenizer: AutoTokenizer,
        max_length: int = 512,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

        # 预 Tokenize
        self.encodings = self.tokenizer(
            self.texts,
            truncation=True,
            max_length=self.max_length,
            padding=False,  # 动态 padding 放到 DataCollator 中处理
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, int]]:
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


#评估指标（Trainer 会在 eval 时回调）
def compute_metrics(eval_preds) -> Dict[str, float]:
    logits, labels = eval_preds
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)

    return {"accuracy": acc, "f1": f1}


#主流程
def main():
    # 可修改的基础参数
    model_name = "roberta-base"
    output_dir = "./checkpoints"      # 模型输出根目录
    best_dir = os.path.join(output_dir, "best")
    result_dir = "./result"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    # 读取数据
    train_df, test_df = load_imdb_frames()

    # 训练/验证划分
    train_df, val_df = train_test_split(
        train_df, test_size=0.2,  stratify=train_df["label"]
    )

    # 初始化分词器
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # 构造 Dataset
    train_ds = TextClsDataset(
        texts=train_df["review"].tolist(),
        labels=train_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=512,
    )
    val_ds = TextClsDataset(
        texts=val_df["review"].tolist(),
        labels=val_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=512,
    )
    test_ds = TextClsDataset(
        texts=test_df["review"].tolist(),
        labels=None,
        tokenizer=tokenizer,
        max_length=512,
    )

    # 动态 padding 的 collator：让一个 batch 内按最长序列 pad
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    # 加载预训练模型（num_labels=2 即二分类）
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )

    # 自动检测是否可用 GPU/混合精度
    use_cuda = torch.cuda.is_available()
    fp16_ok = use_cuda  # 一般有 CUDA 就可以开 fp16

    # 训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,                 # 检查点总目录
        overwrite_output_dir=True,
        num_train_epochs=3,                   # 轮数
        per_device_train_batch_size=8,        # 依据显存可适当调大
        per_device_eval_batch_size=16,
        learning_rate=2e-5,                   # BERT 微调常用学习率
        weight_decay=0.01,
        warmup_ratio=0.06,                    # 也可用 warmup_steps 指定
        logging_steps=100,                    # 日志步频
        logging_dir=os.path.join(output_dir, "logs"),
        eval_strategy="epoch",          # 每个 epoch 结束评估一次
        save_strategy="epoch",                # 每个 epoch 保存一次
        load_best_model_at_end=True,          # 训练结束回滚到验证集最佳
        metric_for_best_model="accuracy",     # “最佳”的度量
        greater_is_better=True,
        save_total_limit=2,                   # 最多保留几个 checkpoint
        fp16=fp16_ok,                         # 混合精度（需要 CUDA）
        gradient_accumulation_steps=1,        # 小显存可增大此值等效扩大 batch
        report_to=[],                         # 关闭 wandb 等外部日志上报
        dataloader_num_workers=2,             # Windows 下可设为 0；Linux 设 2~4
    )

    # 早停
    early_stop = EarlyStoppingCallback(
        early_stopping_patience=2,                    # 容忍 2 次无提升
        early_stopping_threshold=0.0,
    )

    # Trainer 实例
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[early_stop],
    )

    # 训练
    logger.info("Start training …")
    trainer.train()

    # 保存“验证集最优”模型与分词器到 ./checkpoints/best
    logger.info("Saving best model …")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    # 在验证集上做一次最终评估
    logger.info("Final evaluation on validation set …")
    eval_res = trainer.evaluate(eval_dataset=val_ds)
    logger.info("Eval results: %s", eval_res)

    # 对测试集做预测并导出 CSV（id, sentiment）
    logger.info("Predict on test set …")
    preds_out = trainer.predict(test_ds)
    test_logits = preds_out.predictions
    test_pred = np.argmax(test_logits, axis=-1).astype(int)

    out_csv = os.path.join(result_dir, "roberta_trainer_pred.csv")
    pd.DataFrame({"id": test_df["id"], "sentiment": test_pred}).to_csv(
        out_csv, index=False, quoting=3
    )
    logger.info("Prediction saved to %s", out_csv)

    logger.info("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # 打印完整异常堆栈；便于你定位问题
        logging.exception("程序运行失败")
        sys.exit(1)
