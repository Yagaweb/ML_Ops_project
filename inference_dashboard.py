import csv
from io import StringIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


BASELINE = "Базовая"
CURRENT = "Новая"
COLORS = {BASELINE: "#136F82", CURRENT: "#B55320"}


def read_csv(content: bytes) -> pd.DataFrame:
    source = StringIO(content.decode("utf-8-sig"))
    header = next((line for line in source if line.strip()), "")
    try:
        delimiter = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
    except csv.Error:
        delimiter = ","
    source.seek(0)
    frame = pd.read_csv(source, sep=delimiter, dtype=str)
    if not isinstance(frame.index, pd.RangeIndex):
        raise pd.errors.ParserError("В строке больше полей, чем в заголовке.")
    return frame


def numeric_column(column: pd.Series) -> np.ndarray:
    normalized = column.str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(normalized, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def load_sample(label: str, uploaded) -> tuple[int, np.ndarray, dict[str, float]] | None:
    try:
        frame = read_csv(uploaded.getvalue())
    except (UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        st.error(f"Не удалось прочитать файл {uploaded.name}. Загрузите корректный CSV в UTF-8.")
        return None

    if frame.empty:
        st.error(f"В файле {uploaded.name} нет строк с данными.")
        return None

    columns = frame.columns.to_list()
    default = next((i for i, name in enumerate(columns) if name.strip().lower() == "prediction"), None)
    if len(columns) == 1:
        default = 0
    prediction = st.selectbox(
        "Столбец с предсказанием", columns, index=default, placeholder="Выберите столбец", key=f"{label}-prediction"
    )
    if prediction is None:
        return None

    values = numeric_column(frame[prediction])
    valid = np.isfinite(values)
    if not valid.any():
        st.error(f"В столбце «{prediction}» нет конечных числовых предсказаний.")
        return None

    metrics = {}
    if len(columns) > 1:
        actual = st.selectbox(
            "Столбец с фактической ценой", [name for name in columns if name != prediction],
            index=None, placeholder="Необязательно", key=f"{label}-actual",
        )
        if actual is not None:
            target = numeric_column(frame[actual])
            paired = valid & np.isfinite(target)
            if paired.any():
                errors = values[paired] - target[paired]
                metrics = {"Строк с фактами": int(paired.sum()), "MAE": np.abs(errors).mean(),
                           "RMSE": np.sqrt(np.square(errors).mean())}
            else:
                st.warning("Нет строк, где и предсказание, и фактическая цена числовые.")
    return len(frame), values[valid], metrics


def distribution_charts(samples: dict[str, np.ndarray]) -> tuple[go.Figure, go.Figure]:
    combined = np.concatenate(list(samples.values()))
    edges = np.histogram_bin_edges(combined, bins=min(30, max(5, int(np.sqrt(combined.size)))))
    widths = np.diff(edges)
    centers = edges[:-1] + widths / 2
    lower, upper = edges[[0, -1]]
    histogram = go.Figure()
    cumulative = go.Figure()

    for label, values in samples.items():
        counts, _ = np.histogram(values, bins=edges)
        histogram.add_bar(
            name=label, x=centers, y=100 * counts / len(values), width=widths,
            marker_color=COLORS[label], opacity=0.6,
            customdata=np.column_stack((edges[:-1], edges[1:])),
            hovertemplate="Интервал: %{customdata[0]:.2f}–%{customdata[1]:.2f}<br>Доля: %{y:.1f}%",
        )
        unique, frequencies = np.unique(values, return_counts=True)
        cumulative.add_scatter(
            name=label, x=np.r_[lower, unique, upper], y=np.r_[0, 100 * frequencies.cumsum() / len(values), 100],
            mode="lines", line={"shape": "hv", "color": COLORS[label], "width": 2.5},
            hovertemplate="Цена: %{x:.2f}<br>Не выше этой цены: %{y:.1f}%",
        )

    histogram.update_layout(barmode="overlay")
    cumulative.update_yaxes(range=[0, 103])
    for figure, axis_title in ((histogram, "Доля объектов"), (cumulative, "Накопленная доля")):
        figure.update_layout(
            height=320, margin={"l": 5, "r": 10, "t": 35, "b": 5},
            legend={"orientation": "h", "y": 1.07, "x": 0}, showlegend=len(samples) > 1,
            xaxis_title="Предсказанная цена", yaxis_title=axis_title,
        )
        figure.update_yaxes(ticksuffix="%")
    return histogram, cumulative


def main() -> None:
    st.set_page_config(page_title="Анализ предсказаний", page_icon="📊", layout="wide")
    st.title("Анализ предсказаний цены")
    st.caption("Сравните распределения прогнозов цены аренды по двум CSV-файлам.")

    samples = {}
    uploaded_any = False
    for column, label in zip(st.columns(2), (BASELINE, CURRENT)):
        with column:
            uploaded = st.file_uploader(f"{label} выборка", type="csv", key=f"{label}-file")
            if uploaded is not None:
                uploaded_any = True
                sample = load_sample(label, uploaded)
                if sample is not None:
                    samples[label] = sample

    if not uploaded_any:
        if not st.checkbox("Показать сравнение на демо-данных", value=True):
            return
        rng = np.random.default_rng(42)
        samples = {BASELINE: (240, rng.lognormal(4.7, 0.34, 240), {}),
                   CURRENT: (180, rng.lognormal(4.85, 0.42, 180), {})}
        st.caption("Демо-данные синтетические. Загрузите свои CSV, чтобы заменить их.")
    if not samples:
        return

    summary = {}
    metric_columns = st.columns(len(samples) + int(len(samples) == 2))
    for column, (label, (rows, values, metrics)) in zip(metric_columns, samples.items()):
        column.metric(f"{label} · объектов", f"{rows:,}".replace(",", " "))
        column.caption(f"Числовых предсказаний: {len(values)} · Пропущено строк: {rows - len(values)}")
        p05, median, p95 = np.percentile(values, [5, 50, 95])
        summary[label] = {"Среднее": values.mean(), "Медиана": median, "Станд. отклонение": values.std(),
                          "Минимум": values.min(), "5-й процентиль": p05, "95-й процентиль": p95,
                          "Максимум": values.max(), **metrics}
    if len(samples) == 2:
        shift = summary[CURRENT]["Медиана"] - summary[BASELINE]["Медиана"]
        metric_columns[-1].metric("Изменение медианы", f"{shift:+,.2f}")
    else:
        st.caption("Загрузите вторую выборку, чтобы сравнить распределения.")

    histogram, cumulative = distribution_charts({label: sample[1] for label, sample in samples.items()})
    histogram_column, cumulative_column = st.columns(2)
    with histogram_column:
        st.subheader("Гистограмма")
        st.plotly_chart(histogram, key="prediction-histogram", config={"displaylogo": False})
    with cumulative_column:
        st.subheader("Накопленное распределение")
        st.plotly_chart(cumulative, key="prediction-cumulative", config={"displaylogo": False})

    st.subheader("Статистики выборок")
    st.dataframe(pd.DataFrame(summary).round(2), width="stretch")


if __name__ == "__main__":
    main()
