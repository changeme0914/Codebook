import numpy as np
import statsmodels.api as sm

class NormativeModel:
    def __init__(self, n_rois=90):
        self.models = [None] * n_rois  # 每个ROI一个GLM模型

    def fit(self, X, y):
        """
        X: 协变量矩阵 [n_samples, 3]，列依次为 [年龄, 性别, TIV]
        y: 脑区体积矩阵 [n_samples, n_rois]
        """
        X = sm.add_constant(X)  # 添加截距项
        for roi in range(y.shape[1]):
            # 拟合GLM（假设体积符合高斯分布）
            model = sm.GLM(y[:, roi], X, family=sm.families.Gaussian())
            self.models[roi] = model.fit()

    def predict(self, X):
        """预测脑区体积的正常范围"""
        X = sm.add_constant(X)
        y_pred = []
        for roi in range(len(self.models)):
            y_pred.append(self.models[roi].predict(X))
        return np.column_stack(y_pred)  # [n_samples, n_rois]

    def save(self, path):
        np.savez(path, models=self.models)

    def load(self, path):
        data = np.load(path, allow_pickle=True)
        self.models = data['models']