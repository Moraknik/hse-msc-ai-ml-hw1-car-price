"""Streamlit-приложение: оценка стоимости подержанного автомобиля.

Запуск: streamlit run app.py
"""
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from preprocessing import OPTIONAL_COLUMNS, REQUIRED_COLUMNS, clean_raw, prepare_features

BASE_DIR = Path(__file__).parent
TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
TARGET = "selling_price"
NUM_COLS = ["year", "km_driven", "mileage", "engine", "max_power", "torque", "max_torque_rpm", "seats"]
CAT_COLS = ["fuel", "seller_type", "transmission", "owner", "brand"]

st.set_page_config(page_title="Оценка стоимости автомобиля", page_icon="🚗", layout="wide")


@st.cache_resource
def load_artifact():
    with open(BASE_DIR / "model.pickle", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train():
    """Обучающая выборка для раздела EDA: без дублей, с числовыми характеристиками."""
    local = BASE_DIR / "data" / "cars_train.csv"
    raw = pd.read_csv(local if local.exists() else TRAIN_URL)
    features = [c for c in raw.columns if c != TARGET]
    df = clean_raw(raw.drop_duplicates(subset=features).reset_index(drop=True))
    df["brand"] = df["name"].str.split().str[0]
    return df


@st.cache_data
def model_weights(_artifact):
    """Веса финальной модели с названиями признаков."""
    pipeline = _artifact["model"].regressor_
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    weights = pd.DataFrame({"feature": names, "weight": pipeline.named_steps["ridge"].coef_})
    weights["group"] = np.where(weights["feature"].str.startswith("num__"), "Числовые", "Категориальные")
    for prefix, label in [("cat__brand_", "Марка"), ("cat__model_", "Модель")]:
        weights.loc[weights["feature"].str.startswith(prefix), "group"] = label
    weights["feature"] = weights["feature"].str.replace(r"^(num|cat)__", "", regex=True)
    weights["effect_pct"] = (np.exp(weights["weight"]) - 1) * 100
    return weights


def predict(raw, artifact):
    features, notes = prepare_features(raw, artifact)
    return artifact["model"].predict(features), notes


artifact = load_artifact()
train = load_train()

st.title("Оценка стоимости подержанного автомобиля")
st.caption(
    "ДЗ 1 по курсу «Машинное обучение» (PRO). Модель: гребневая регрессия на логарифме цены. "
    f"На тестовой выборке R² = {artifact['metrics']['R2 test']:.3f}, "
    f"в пределах 10% от реальной цены: {artifact['metrics']['business_10pct']:.0%} прогнозов."
)

tab_eda, tab_predict, tab_weights = st.tabs(["Данные (EDA)", "Прогноз цены", "Веса модели"])

# ---------------------------------------------------------------- EDA
with tab_eda:
    st.subheader("Обучающая выборка")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Объявлений (без дублей)", f"{len(train):,}".replace(",", " "))
    c2.metric("Медианная цена", f"{train[TARGET].median():,.0f}".replace(",", " "))
    c3.metric("Марок", train["brand"].nunique())
    c4.metric("Годы выпуска", f"{train['year'].min()}–{train['year'].max()}")

    log_price = st.toggle("Логарифмическая шкала цены", value=True,
                          help="Цена сильно скошена вправо; в логарифмической шкале зависимости видны лучше.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Распределение цены**")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        sns.histplot(train[TARGET], bins=50, log_scale=log_price, ax=ax)
        ax.set_xlabel("цена"); ax.set_ylabel("число объявлений")
        st.pyplot(fig); plt.close(fig)
        st.caption("Большинство машин стоит до 1 млн, но есть длинный хвост дорогих. Поэтому модель обучается на логарифме цены.")
    with right:
        st.markdown("**Цена по категориям**")
        cat = st.selectbox("Категориальный признак", CAT_COLS, index=2, key="eda_cat")
        data = train
        if cat == "brand":
            top = train["brand"].value_counts().head(12).index
            data = train[train["brand"].isin(top)]
        order = data.groupby(cat)[TARGET].median().sort_values(ascending=False).index
        fig, ax = plt.subplots(figsize=(6, 3.6))
        sns.boxplot(data=data, x=cat, y=TARGET, order=order, ax=ax, fliersize=2)
        if log_price:
            ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=35); ax.set_xlabel(""); ax.set_ylabel("цена")
        st.pyplot(fig); plt.close(fig)
        st.caption("Категории отсортированы по медианной цене. Для марок показаны 12 самых частых.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Цена и числовой признак**")
        num = st.selectbox("Числовой признак", NUM_COLS, index=0, key="eda_num")
        hue = st.selectbox("Цвет точек", ["transmission", "fuel", "seller_type", "owner"], key="eda_hue")
        plot_data = train.dropna(subset=[num])
        if num == "km_driven":
            plot_data = plot_data[plot_data[num] < plot_data[num].quantile(0.995)]
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=plot_data, x=num, y=TARGET, hue=hue, s=10, alpha=0.5, ax=ax)
        if log_price:
            ax.set_yscale("log")
        ax.set_ylabel("цена")
        st.pyplot(fig); plt.close(fig)
        if num == "km_driven":
            st.caption("Для наглядности скрыты 0.5% объявлений с самым большим пробегом (есть выброс 2.36 млн км).")
    with right:
        st.markdown("**Корреляции числовых признаков**")
        method = st.radio("Тип корреляции", ["spearman", "pearson"], horizontal=True,
                          help="Спирмен ловит любую монотонную связь, Пирсон только линейную.")
        fig, ax = plt.subplots(figsize=(6, 4.6))
        sns.heatmap(train[NUM_COLS + [TARGET]].corr(method=method), annot=True, fmt=".2f", cmap="coolwarm",
                    vmin=-1, vmax=1, annot_kws={"size": 7}, ax=ax)
        st.pyplot(fig); plt.close(fig)
        st.caption("Мощность, момент и объём двигателя сильно связаны между собой. С ценой сильнее всего связаны год и мощность.")

    with st.expander("Посмотреть данные"):
        st.dataframe(train.drop(columns=["brand"]).head(200), width="stretch")

# ---------------------------------------------------------------- Прогноз
with tab_predict:
    st.subheader("Прогноз цены")
    st.markdown(
        "Данные можно подавать в исходном виде, как в объявлениях: `23.4 kmpl`, `1248 CC`, `74 bhp`, `190Nm@ 2000rpm`. "
        "Приложение само уберёт единицы измерения, заполнит пропуски и посчитает нужные признаки."
    )
    mode = st.radio("Способ ввода", ["Один автомобиль (форма)", "Несколько автомобилей (csv-файл)"], horizontal=True)

    if mode.startswith("Один"):
        known = artifact["known_categories"]
        med = artifact["medians"]
        with st.form("single_car"):
            a, b, c = st.columns(3)
            name = a.text_input("Название (марка, модель, комплектация)", "Maruti Swift Dzire VDI",
                                help="Первое слово считается маркой, первые два слова моделью.")
            year = b.number_input("Год выпуска", min_value=1980, max_value=2030, value=2014, step=1)
            km_driven = c.number_input("Пробег, км", min_value=0, max_value=3_000_000, value=70_000, step=1000)
            fuel = a.selectbox("Топливо", known["fuel"], index=known["fuel"].index("Diesel"))
            seller_type = b.selectbox("Продавец", known["seller_type"], index=known["seller_type"].index("Individual"))
            transmission = c.selectbox("Коробка передач", known["transmission"], index=known["transmission"].index("Manual"))
            owner = a.selectbox("Владелец", known["owner"], index=known["owner"].index("First Owner"))
            seats = b.number_input("Число мест", min_value=2, max_value=14, value=int(med["seats"]), step=1)
            st.markdown("Технические характеристики. Если значение неизвестно, оставьте поле пустым: подставится медиана.")
            d, e, f, g = st.columns(4)
            mileage = d.text_input("Расход (mileage)", "23.4 kmpl")
            engine = e.text_input("Объём двигателя (engine)", "1248 CC")
            max_power = f.text_input("Мощность (max_power)", "74 bhp")
            torque = g.text_input("Крутящий момент (torque)", "190Nm@ 2000rpm")
            submitted = st.form_submit_button("Оценить", type="primary")

        if submitted:
            raw = pd.DataFrame([{
                "name": name, "year": year, "km_driven": km_driven, "fuel": fuel, "seller_type": seller_type,
                "transmission": transmission, "owner": owner, "mileage": mileage or np.nan, "engine": engine or np.nan,
                "max_power": max_power or np.nan, "torque": torque or np.nan, "seats": seats,
            }])
            if not name.strip():
                st.error("Укажите название автомобиля.")
            else:
                try:
                    price, notes = predict(raw, artifact)
                    st.metric("Оценка стоимости", f"{price[0]:,.0f}".replace(",", " "))
                    st.caption("Цена в тех же единицах, что и в обучающих данных (индийские рупии). "
                               "На тестовых данных в коридор ±10% от реальной цены попадает около 42% прогнозов.")
                    brand_known = name.split()[0] in set(train["brand"])
                    if not brand_known:
                        st.warning("Такой марки не было в обучающих данных: оценка строится только по характеристикам и менее надёжна.")
                    for note in notes:
                        st.info(note)
                except ValueError as err:
                    st.error(str(err))
    else:
        st.markdown(
            f"**Обязательные столбцы:** `{'`, `'.join(REQUIRED_COLUMNS)}`. "
            f"**Необязательные** (пропуски заполняются медианой): `{'`, `'.join(OPTIONAL_COLUMNS)}`. "
            f"Если в файле есть столбец `{TARGET}`, приложение дополнительно посчитает качество прогноза."
        )
        example = pd.read_csv(BASE_DIR / "data" / "example_input.csv") if (BASE_DIR / "data" / "example_input.csv").exists() else None
        if example is not None:
            st.download_button("Скачать пример файла", example.to_csv(index=False).encode("utf-8"),
                               file_name="example_input.csv", mime="text/csv")
        uploaded = st.file_uploader("csv-файл с автомобилями", type=["csv"])
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
            except Exception as err:  # noqa: BLE001
                st.error(f"Не удалось прочитать файл как csv: {err}")
                raw = None
            if raw is not None:
                try:
                    price, notes = predict(raw, artifact)
                    result = raw.copy()
                    result.insert(0, "predicted_price", np.round(price).astype(int))
                    for note in notes:
                        st.info(note)
                    st.success(f"Готово: оценено автомобилей: {len(result)}")
                    if TARGET in raw.columns and pd.to_numeric(raw[TARGET], errors="coerce").notna().all():
                        y_true = pd.to_numeric(raw[TARGET]).values
                        rel = np.abs(price - y_true) / y_true
                        m1, m2, m3 = st.columns(3)
                        if len(y_true) > 1 and np.var(y_true) > 0:
                            m1.metric("R²", f"{1 - ((y_true - price) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum():.3f}")
                        m2.metric("Прогнозов в пределах 10%", f"{(rel <= 0.1).mean():.0%}")
                        m3.metric("Медианная ошибка", f"{np.median(rel):.0%}")
                    st.dataframe(result, width="stretch")
                    st.download_button("Скачать результат", result.to_csv(index=False).encode("utf-8"),
                                       file_name="predictions.csv", mime="text/csv")
                except ValueError as err:
                    st.error(str(err))

# ---------------------------------------------------------------- Веса
with tab_weights:
    st.subheader("Веса обученной модели")
    weights = model_weights(artifact)
    st.markdown(
        "Модель линейная и предсказывает **логарифм цены**, поэтому вес показывает, на сколько процентов меняется цена "
        "при прочих равных: для числового признака при росте на одно стандартное отклонение, для категории по сравнению "
        "с базовой категорией. Пересчёт в проценты: `exp(вес) − 1`."
    )
    a, b = st.columns([2, 1])
    groups = a.multiselect("Группы признаков", ["Числовые", "Категориальные", "Марка", "Модель"],
                           default=["Числовые", "Категориальные", "Марка"])
    top_n = b.slider("Сколько признаков показать", 5, 60, 25)
    shown = weights[weights["group"].isin(groups)]
    shown = shown.reindex(shown["weight"].abs().sort_values(ascending=False).index).head(top_n)
    if shown.empty:
        st.info("Выберите хотя бы одну группу признаков.")
    else:
        fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(shown))))
        colors = ["tab:green" if w > 0 else "tab:red" for w in shown["weight"]]
        ax.barh(shown["feature"][::-1], shown["weight"][::-1], color=colors[::-1])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("вес (в логарифме цены)")
        ax.tick_params(axis="y", labelsize=8)
        st.pyplot(fig); plt.close(fig)
        st.caption("Зелёные признаки увеличивают цену, красные уменьшают. Показаны самые большие по модулю веса из выбранных групп.")
        table = shown[["feature", "group", "weight", "effect_pct"]].rename(
            columns={"feature": "признак", "group": "группа", "weight": "вес", "effect_pct": "влияние на цену, %"})
        st.dataframe(table.style.format({"вес": "{:.3f}", "влияние на цену, %": "{:+.1f}"}), width="stretch", hide_index=True)
    st.caption(
        f"Всего признаков после кодирования: {len(weights)}. Мощность, момент и объём двигателя сильно скоррелированы, "
        "поэтому их веса нельзя читать по отдельности: модель распределяет общий эффект между ними."
    )
