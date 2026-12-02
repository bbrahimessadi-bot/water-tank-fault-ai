import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

# 1. إعداد مجلد المخرجات وضمان قابلية التكرار
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
rng = np.random.default_rng(42)

SAMPLES_PER_CLASS = 60  # 240 عينة إجمالية (60 لكل حالة) لضمان توازن واضح وواقعية أكبر


def generate_water_tank_dataset(n_per_class: int = 60) -> pd.DataFrame:
    """
    توليد بيانات قياس لخزان ماء ومضخة مع ضوضاء قياس (Noise):
    - level_pct: نسبة امتلاء الخزان (0 إلى 100 %)
    - pump_on: حالة المضخة (0 = متوقفة، 1 = تعمل)
    - flow_lpm: معدل تدفق المياه (L/min)
    - current_a: تيار المضخة (Amperes)
    - low_sensor / high_sensor: حساسا المستوى الأدنى والأقصى (0/1)
    """
    rows = []

    # 1) Normal: تشغيل طبيعي ومتسق
    for _ in range(n_per_class):
        pump_on = int(rng.integers(0, 2))
        if pump_on == 1:
            level = float(np.clip(rng.uniform(22.0, 85.0), 0, 100))
            flow = float(np.clip(rng.normal(18.0, 1.8), 5.0, 30.0))
            current = float(np.clip(rng.normal(4.2, 0.35), 2.5, 6.0))
        else:
            level = float(np.clip(rng.uniform(30.0, 90.0), 0, 100))
            flow = float(np.clip(rng.normal(0.0, 0.25), 0.0, 1.5))
            current = float(np.clip(rng.normal(0.05, 0.03), 0.0, 0.25))

        low_s = 1 if level > 15.0 else 0
        high_s = 1 if level >= 90.0 else 0
        rows.append([level, pump_on, flow, current, low_s, high_s, "Normal"])

    # 2) Dry_Run: المضخة تعمل (1) لكن المستوى منخفض جداً والتدفق يكاد يكون معدوماً
    for _ in range(n_per_class):
        pump_on = 1
        level = float(np.clip(rng.normal(7.0, 3.0), 0.0, 14.0))
        flow = float(np.clip(rng.normal(0.8, 0.5), 0.0, 2.5))
        current = float(np.clip(rng.normal(2.1, 0.3), 1.0, 3.2))  # تيار أقل من الحمل الطبيعي
        low_s = 1 if level > 15.0 else 0
        high_s = 0
        rows.append([level, pump_on, flow, current, low_s, high_s, "Dry_Run"])

    # 3) Sensor_Fault: تناقض في قراءات الحساسات (مثلاً high_sensor=1 مع low_sensor=0 أو مستوى منخفض)
    for _ in range(n_per_class):
        pump_on = int(rng.integers(0, 2))
        level = float(np.clip(rng.uniform(10.0, 55.0), 0.0, 100.0))
        flow = float(np.clip(rng.normal(14.0 if pump_on else 0.0, 1.5), 0.0, 28.0))
        current = float(np.clip(rng.normal(4.0 if pump_on else 0.05, 0.3), 0.0, 5.8))
        low_s = 0
        high_s = 1  # حالة مستحيلة فيزيائياً إذا كان المستوى منخفضاً أو الحساس السفلي صفراً
        rows.append([level, pump_on, flow, current, low_s, high_s, "Sensor_Fault"])

    # 4) Leakage_Overflow: تدفق أو ارتفاع غير طبيعي والمضخة متوقفة (0)
    for _ in range(n_per_class):
        pump_on = 0
        level = float(np.clip(rng.uniform(40.0, 98.0), 0.0, 100.0))
        flow = float(np.clip(rng.normal(9.5, 2.2), 3.5, 20.0))  # تدفق مستمر رغم أن المضخة متوقفة
        current = float(np.clip(rng.normal(0.06, 0.04), 0.0, 0.25))
        low_s = 1 if level > 15.0 else 0
        high_s = 1 if level >= 90.0 else 0
        rows.append([level, pump_on, flow, current, low_s, high_s, "Leakage_Overflow"])

    columns = [
        "level_pct",
        "pump_on",
        "flow_lpm",
        "current_a",
        "low_sensor",
        "high_sensor",
        "fault_label",
    ]
    df = pd.DataFrame(rows, columns=columns)
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def measure_model_size_kb(model) -> float:
    """تقدير حجم النموذج التسلسلي بالكيلوبايت (KB)."""
    payload = pickle.dumps(model)
    return len(payload) / 1024.0


def measure_latency_us_per_sample(model, X_samples: np.ndarray, repeats: int = 200) -> float:
    """قياس متوسط زمن التنفيذ للعينة الواحدة بالميكروثانية (µs/sample)."""
    # تسخين أولي لتقليل أثر التهيئة
    _ = model.predict(X_samples[: min(5, len(X_samples))])

    total_time_sec = 0.0
    n_samples = len(X_samples)
    for _ in range(repeats):
        start = time.perf_counter()
        _ = model.predict(X_samples)
        end = time.perf_counter()
        total_time_sec += end - start

    avg_per_batch_sec = total_time_sec / repeats
    return (avg_per_batch_sec / n_samples) * 1e6


def main():
    print("=== 1. توليد وفحص بيانات نظام خزان الماء ===")
    df = generate_water_tank_dataset(SAMPLES_PER_CLASS)
    csv_path = os.path.join(OUTPUT_DIR, "water_tank_data.csv")
    df.to_csv(csv_path, index=False)

    print(f"عدد العينات: {len(df)} | عدد الأعمدة: {df.shape[1]}")
    print("توزيع الحالات:\n", df["fault_label"].value_counts())

    feature_cols = [
        "level_pct",
        "pump_on",
        "flow_lpm",
        "current_a",
        "low_sensor",
        "high_sensor",
    ]
    X = df[feature_cols].values
    y = df["fault_label"].values
    class_names = sorted(df["fault_label"].unique())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Decision Tree (depth=3)": DecisionTreeClassifier(max_depth=3, random_state=42),
        "KNN (k=3)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
    }

    print("\n=== 2. تدريب النماذج وتقييم الأخطاء والذاكرة والزمن ===")
    results = []
    predictions = {}

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        predictions[name] = y_pred

        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        error_rate = 1.0 - acc
        cv_scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")

        size_kb = measure_model_size_kb(clf)
        latency_us = measure_latency_us_per_sample(clf, X_test, repeats=200)

        results.append(
            {
                "Algorithm": name,
                "Accuracy": round(acc, 4),
                "Error Rate": round(error_rate, 4),
                "Balanced Acc": round(bal_acc, 4),
                "Macro F1": round(macro_f1, 4),
                "5-Fold CV Acc": round(float(cv_scores.mean()), 4),
                "Size (KB)": round(size_kb, 2),
                "Latency (us/sample)": round(latency_us, 1),
            }
        )

        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred, zero_division=0))

    results_df = pd.DataFrame(results)
    print("\n=== جدول المقارنة النهائي ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    # 3. رسم مصفوفات الالتباس (Confusion Matrices) لدراسة الأخطاء
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, y_pred) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_test, y_pred, labels=class_names)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Confusion Matrix: {name}")
        ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "1_confusion_matrices.png"), dpi=150)
    plt.close()

    # 4. رسم شجرة القرار لتوضيح قواعد التشخيص المدمجة
    dt_model = models["Decision Tree (depth=3)"]
    plt.figure(figsize=(16, 8))
    plot_tree(
        dt_model,
        feature_names=feature_cols,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title("Decision Tree Rules (max_depth=3) - Water Tank Fault Detection")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "2_decision_tree_rules.png"), dpi=150)
    plt.close()

    # 5. اختبار قياس جديد (حالة تشغيل جاف محتملة: مستوى منخفض 6% والمضخة تعمل 1)
    sample_new = np.array([[6.0, 1, 0.5, 2.0, 0, 0]])
    print("\n=== 3. اختبار قياس جديد: level=6%, pump_on=1, flow=0.5 L/min, current=2.0 A ===")
    dt_pred = models["Decision Tree (depth=3)"].predict(sample_new)[0]
    knn_pred = models["KNN (k=3)"].predict(sample_new)[0]
    print(f"توقع Decision Tree: {dt_pred} | توقع KNN: {knn_pred}")
    print(f"تم حفظ جميع المخرجات في المجلد: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()