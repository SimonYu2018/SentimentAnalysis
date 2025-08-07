import sys
import os
import jieba
import pandas as pd
import torch
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QTextEdit, QPushButton,
    QVBoxLayout, QFileDialog, QMessageBox, QHBoxLayout, QSpacerItem, QSizePolicy, QGroupBox
)
from PyQt5.QtGui import QFont
from PyQt5.QtCore import Qt
from wordcloud import WordCloud,STOPWORDS
from model.model import MultiCnnBiLSTMAttentionClassifier
from model.utils import load_vocab_and_embeddings, predict_sentiment

#中文停用词
CHINESE_STOPWORDS = set([
    "的","了","和","是","就","都","而","及","与","或","一个","我们","你们",
    # … 你可以根据需要继续添加
])
#合并默认的英文stopwords
CHINESE_STOPWORDS |= STOPWORDS  # 包含英文 stopwords

def resource_path(relative_path):
    if hasattr(sys, 'frozen'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

class SentimentApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("课程评论情感分析系统")
        # self.setWindowIcon(QIcon("your_logo.png"))  # 可选
        self.resize(1200, 900)
        self.setMinimumSize(780, 480)


        announce = QLabel("📢 批量导入需要包含 comment 列")
        announce.setFont(QFont("微软雅黑", 15))
        announce.setStyleSheet("color:#6a7899; margin-bottom:18px; margin-left:12px;")

        # ========== 输入区卡片 ==========
        input_group = QGroupBox()
        input_group.setStyleSheet("""
                   QGroupBox {
                       border: 1.5px solid #d8dee9;
                       border-radius: 18px;
                       background: #f9fafd;
                       margin-top: 10px;
                       box-shadow: 0 2px 20px 2px rgba(100,120,200,0.06);
                   }
               """)
        input_layout = QVBoxLayout()
        label = QLabel("请输入或批量导入课程评论")
        label.setFont(QFont("微软雅黑", 20, QFont.Bold))
        label.setStyleSheet("margin-top:16px; margin-bottom:8px; color: #2c3456;")
        self.text_edit = QTextEdit()
        self.text_edit.setPlaceholderText("请输入评论内容（支持单条或批量导入）...")
        self.text_edit.setFont(QFont("微软雅黑", 16))
        self.text_edit.setMinimumHeight(180)
        self.text_edit.setStyleSheet("""
            QTextEdit {
                border: 1.5px solid #b4bccc;
                border-radius: 10px;
                background: #fff;
                padding: 10px;
            }
        """)
        self.result = QLabel("情感结果：")
        self.result.setFont(QFont("微软雅黑", 18))
        self.result.setStyleSheet("margin-top:16px; margin-bottom:10px; color: #22577A; min-height:34px;")
        input_layout.addWidget(label)
        input_layout.addWidget(self.text_edit, stretch=5)
        input_layout.addWidget(self.result)
        input_group.setLayout(input_layout)

        # ========== 右侧按钮列 ==========
        self.button_clear = QPushButton("清空内容")
        self.button_analyze = QPushButton("单条分析")
        self.button_batch = QPushButton("批量导入")
        self.button_export = QPushButton("结果导出")

        for btn in [self.button_clear,self.button_analyze, self.button_batch, self.button_export]:
            btn.setMinimumHeight(54)
            btn.setFont(QFont("微软雅黑", 17, QFont.Bold))
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet("""
                       QPushButton {
                           background: #e3eafc;
                           color: #355c7d;
                           border-radius: 12px;
                           border: 1.5px solid #bed6f8;
                           margin-bottom: 28px;
                           font-weight: bold;
                           letter-spacing: 1px;
                           transition: background 0.3s;
                       }
                       QPushButton:hover {
                           background: #bed6f8;
                           color: #17345b;
                           border: 2px solid #7fa6ee;
                       }
                   """)

        button_layout = QVBoxLayout()
        button_layout.addStretch(2)
        button_layout.addWidget(self.button_clear)
        button_layout.addWidget(self.button_analyze)
        button_layout.addWidget(self.button_batch)
        button_layout.addWidget(self.button_export)
        button_layout.addStretch(3)

        # ========== 横向自适应布局 ==========
        content_layout = QHBoxLayout()
        content_layout.addWidget(input_group, stretch=7)
        content_layout.addSpacing(24)
        content_layout.addLayout(button_layout, stretch=2)

        # ========== 总体竖向自适应布局 ==========
        main_layout = QVBoxLayout()
        main_layout.addWidget(announce)
        main_layout.addLayout(content_layout)
        main_layout.setStretch(2, 20)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(24, 12, 24, 16)
        self.setLayout(main_layout)

        # ====== 加载模型 ======
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        assets_path =resource_path("./assets")
        self.word2idx, embedding_matrix = load_vocab_and_embeddings(assets_path)
        self.model = MultiCnnBiLSTMAttentionClassifier(embedding_matrix).to(self.device)
        model_path =resource_path("./assets/cnn_bilstm_attention_model.pt")
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.cuda(self.device)
        self.model.eval()

        # ====== 功能绑定 ======
        self.button_clear.clicked.connect(self.clear_content)
        self.button_analyze.clicked.connect(self.analyze_single)
        self.button_batch.clicked.connect(self.batch_import)
        self.button_export.clicked.connect(self.export_results)

        # 保存分析结果
        self.batch_comments = []
        self.batch_results = []



    def clear_content(self):
        self.text_edit.clear()
        self.result.setText("情感结果：")

    def analyze_single(self):
        self.result.setText("情感结果：")
        comment = self.text_edit.toPlainText()
        if comment.strip():
            sentiment = predict_sentiment(self.model, comment, self.word2idx, self.device)
            self.result.setText(f"情感结果：{sentiment}")
        else:
            self.result.setText("请输入有效评论文本！")


    def batch_import(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择CSV文件", "", "CSV Files (*.csv)")
        if file_path:
            try:
                df = pd.read_csv(file_path)
                if 'comment' not in df.columns:
                    QMessageBox.warning(self, "错误", "CSV文件必须包含 'comment' 列！")
                    return
                self.batch_comments = df['comment'].tolist()
                self.batch_results = [predict_sentiment(self.model, text, self.word2idx, self.device) for text in self.batch_comments]
                QMessageBox.information(self, "成功", f"成功分析 {len(self.batch_comments)} 条评论！")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"导入失败：{str(e)}")

    def export_results(self):
        if not self.batch_comments or not self.batch_results:
            QMessageBox.warning(self, "错误", "请先批量分析后再导出！")
            return
        save_path, _ = QFileDialog.getSaveFileName(self, "保存CSV文件", "", "CSV Files (*.csv)")
        if save_path:
            df = pd.DataFrame({'comment': self.batch_comments, 'sentiment_label': self.batch_results})
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            # 取得当前目录
            save_dir = os.path.dirname(save_path)
        # ===== 生成正面与负面词云图（并保存为图片）=====
            pos_texts = [self.batch_comments[i] for i, res in enumerate(self.batch_results) if res in ("积极", "positive", 2)]
            neu_texts = [self.batch_comments[i] for i, res in enumerate(self.batch_results) if res in ("中性", "negative", 0)]
            neg_texts = [self.batch_comments[i] for i, res in enumerate(self.batch_results) if res in ("消极", "negative", 0)]

            for label, texts in [("pos", pos_texts), ("neu", neu_texts), ("neg", neg_texts)]:
                if not texts:
                    continue

                tokens = jieba.lcut(" ".join(texts))

                #  过滤停用词
                filtered_tokens = [
                    t for t in tokens
                    if t.strip()  # 非空
                       and t not in CHINESE_STOPWORDS
                       and len(t) > 1  # 只保留长度 >1 的词
                ]

                # 4. 生成词云：把 CHINESE_STOPWORDS 也传给 WordCloud，双保险
                wc = WordCloud(
                    font_path="msyh.ttc",
                    width=800, height=400,
                    background_color="white",
                    stopwords=CHINESE_STOPWORDS
                ).generate(" ".join(filtered_tokens))

                # 5. 保存
                save_dir = os.path.dirname(save_path)
                wc.to_file(os.path.join(save_dir, f"{label}_wordcloud.png"))

            QMessageBox.information(
                self, "成功",
                f"结果已保存至：{save_path}\n词云图已自动保存至同名文件夹下！"
            )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet("""
        QWidget { font-family: 微软雅黑; background: #f4f6fb; }
    """)
    window = SentimentApp()
    window.show()
    sys.exit(app.exec_())
