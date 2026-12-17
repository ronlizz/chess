"""Аудит данных: шахматные партии."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)
NUM = ["turns", "white_rating", "black_rating", "opening_ply"]


def title(text):
    print(f"\n===== {text} =====")


def iqr_mask(s):
    """True для значений за границами 1.5 * IQR."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)


raw = pd.read_csv(ROOT / "data" / "games.csv")
df = raw.copy()  # исходные данные не меняем

title("1. Общая статистика")
print("Строк и столбцов:", df.shape)
df.info()
print(df[NUM].describe().round(2).T.to_string())

title("2. Пропуски")
print(df.isna().sum().to_string())
# скрытые пропуски: пустые строки, "?", "nan" и т.п.
markers = ["", "?", "-", "na", "n/a", "nan", "null", "none"]
text_cols = df.select_dtypes(exclude=["number", "bool"]).columns
for col in text_cols:
    df.loc[df[col].str.strip().str.lower().isin(markers), col] = pd.NA
print("Всего пропусков с учётом скрытых:", df.isna().sum().sum())
# заполнение: числа медианой, остальное модой
for col in df.columns[df.isna().any()]:
    if col in NUM:
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])
print("Пропусков после заполнения:", df.isna().sum().sum())

title("3. Дубликаты")
print("Полные копии:", df.duplicated().sum())
df = df.drop_duplicates()
print("Повторы id после этого:", df["id"].duplicated().sum())
repeated = df[df["id"].duplicated(keep=False)]
differs = repeated.groupby("id").nunique().gt(1).sum()
print("В каких столбцах различаются строки с одним id:")
print(differs[differs > 0].to_string())
# различается только время (разная точность записи), это та же партия
df = df.drop_duplicates(subset="id", keep="first")
print("Строк после удаления дубликатов:", len(df))

title("4. Константные признаки")
constant = [c for c in df.columns if df[c].nunique(dropna=False) == 1]
print("Константные:", constant or "нет")
top_share = df.apply(lambda s: s.value_counts(normalize=True).iloc[0])
print("Доля самого частого значения:")
print(top_share.sort_values(ascending=False).head(5).round(3).to_string())

title("5. Баланс классов")
for col in ["winner", "victory_status", "rated"]:
    table = pd.DataFrame({"число": df[col].value_counts(),
                          "доля, %": (df[col].value_counts(normalize=True) * 100).round(2)})
    print(f"\n{col}\n{table.to_string()}")
df["winner"].value_counts().plot.bar(title="winner", rot=0)
plt.tight_layout()
plt.savefig(PLOTS / "class_balance.png")
plt.close()

title("6. Распределения числовых признаков")
df[NUM].hist(bins=40, figsize=(10, 7))
plt.tight_layout()
plt.savefig(PLOTS / "histograms.png")
plt.close()
print("Асимметрия (skew):")
print(df[NUM].skew().round(2).to_string())

title("7. Boxplot и выбросы")
fig, axes = plt.subplots(1, len(NUM), figsize=(12, 5))
for ax, col in zip(axes, NUM):
    ax.boxplot(df[col])
    ax.set_title(col)
    m = iqr_mask(df[col])
    print(f"{col}: выбросов {m.sum()} ({m.mean():.2%}), "
          f"min={df[col].min()}, max={df[col].max()}")
plt.tight_layout()
plt.savefig(PLOTS / "boxplots.png")
plt.close()

title("Согласованность")
moves_count = df["moves"].str.split().str.len()
checks = {
    "turns не равно числу ходов в moves": moves_count != df["turns"],
    "opening_ply больше turns": df["opening_ply"] > df["turns"],
    "конец партии раньше начала": df["last_move_at"] < df["created_at"],
    "время начала равно времени конца": df["last_move_at"] == df["created_at"],
    "draw без winner=draw": (df["victory_status"] == "draw") & (df["winner"] != "draw"),
    "игрок играет сам с собой": df["white_id"] == df["black_id"],
    "партии из 1-2 полуходов": df["turns"] <= 2,
}
for name, mask in checks.items():
    print(f"{name}: {mask.sum()}")

title("8. Профиль исходной таблицы")
n = len(raw)
rows = [
    ("Ячейки с пропусками", raw.isna().sum().sum(), raw.size),
    ("Полные повторы сверх первой строки", raw.duplicated().sum(), n),
    ("Повторы id сверх первой строки", raw["id"].duplicated().sum(), n),
    ("Время начала равно времени конца", (raw["created_at"] == raw["last_move_at"]).sum(), n),
]
rows += [(f"Выбросы по IQR: {c}", iqr_mask(raw[c]).sum(), n) for c in NUM]
profile = pd.DataFrame(rows, columns=["Проверка", "Нарушения", "База"])
profile["Доля, %"] = (profile["Нарушения"] / profile["База"] * 100).round(2)
print(profile.to_string(index=False))
profile.to_csv(ROOT / "profile.csv", index=False)

df.to_csv(ROOT / "data" / "games_clean.csv", index=False)