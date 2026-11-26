
import json
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
from pathlib import Path
from datetime import date

# =====================================
# 1. 기본 설정
# =====================================

st.set_page_config(
    page_title="FitProgress AI",
    page_icon="💪",
    layout="wide"
)

DATA_FILE = Path(__file__).parent / "workout_records.csv"

EXERCISES = {
    "가슴": [
        "벤치프레스", "인클라인 벤치프레스",
        "덤벨프레스", "체스트프레스", "펙덱플라이"
    ],
    "등": [
        "데드리프트", "바벨로우", "랫풀다운",
        "시티드로우", "풀업"
    ],
    "하체": [
        "스쿼트", "레그프레스", "레그익스텐션",
        "레그컬", "런지"
    ],
    "어깨": [
        "숄더프레스", "사이드레터럴레이즈",
        "리어델트 플라이"
    ],
    "팔": [
        "바벨컬", "덤벨컬", "해머컬",
        "트라이셉스 푸시다운"
    ],
    "코어": [
        "크런치", "레그레이즈", "플랭크"
    ]
}

CUSTOM_FILE = Path(__file__).parent / "custom_exercises.json"

def load_custom_exercises():
    if not CUSTOM_FILE.exists():
        return {}
    try:
        data = json.loads(CUSTOM_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or any(not isinstance(v, list) or any(not isinstance(n, str) for n in v) for v in data.values()):
            raise ValueError("Invalid exercise list")
        return data
    except (OSError, ValueError):
        st.warning("사용자 운동 목록을 읽을 수 없습니다. 기존 파일을 확인해 주세요.")
        return None

custom_exercises = load_custom_exercises()
for part, names in (custom_exercises or {}).items():
    if part in EXERCISES:
        EXERCISES[part] = list(dict.fromkeys(EXERCISES[part] + names))

COLUMNS = [
    "날짜", "운동부위", "운동종류",
    "중량", "반복횟수", "세트수",
    "운동볼륨", "추정1RM"
]


# =====================================
# 2. 운동기록 불러오기
# =====================================

def load_records():
    if DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
        if df.empty:
            return pd.DataFrame(columns=COLUMNS)
        df["날짜"] = pd.to_datetime(
    df["날짜"],
    format="mixed"
)
        return df

    return pd.DataFrame(columns=COLUMNS)


def save_record(record):
    df = load_records()
    new_df = pd.DataFrame([record])
    df = pd.concat([df, new_df], ignore_index=True)
    df.to_csv(DATA_FILE, index=False, encoding="utf-8-sig")


def workout_summary(data):
    return (data.groupby(["날짜", "운동부위", "운동종류"], sort=False)
            .agg(세트수=("세트수", "sum"), 최고중량=("중량", "max"),
                 운동볼륨=("운동볼륨", "sum"), 추정1RM=("추정1RM", "max"))
            .reset_index().sort_values("날짜", ascending=False, kind="stable"))


# =====================================
# 3. 화면 구성
# =====================================

st.markdown("""
<style>
[data-testid="stAppViewContainer"] .block-container {max-width: 1440px; padding-top: 2.5rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {background: #1C2333; border: 1px solid #334155; border-radius: 14px; padding: 16px; min-width: 0;}
[data-testid="stMetricValue"] {color: #A3E635; font-size: clamp(1.2rem, 2.2vw, 2rem);}
[data-testid="stSidebar"] {border-right: 1px solid #334155;}
[data-testid="stSidebar"] [role="radiogroup"] {gap: 0.65rem;}
[data-testid="stForm"] {border: 1px solid #334155; border-radius: 14px;}
.fit-brand {font-size: 1.55rem; font-weight: 850; color: #A3E635; letter-spacing: -0.04em;}
.fit-tag {font-size: 0.72rem; color: #94A3B8; letter-spacing: 0.12em; margin-bottom: 1rem;}
.fit-hero {background: linear-gradient(110deg,#1C2333,#26372B); border: 1px solid #3B5134; border-radius: 16px; padding: 24px; margin-bottom: 20px;}
.fit-hero h1 {font-size: 2rem; margin: 0; padding: 0; color: #F8FAFC;}
.fit-hero p {color: #CBD5E1; margin: 8px 0 0;}
.fit-kicker {color: #A3E635; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.12em; margin-bottom: 8px;}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="fit-brand">FITPROGRESS AI</div><div class="fit-tag">TRACK · ANALYZE · IMPROVE</div>', unsafe_allow_html=True)
MENU_ICONS = {
    "대시보드": "📊", "운동기록 입력": "➕", "운동 성장 분석": "📈",
    "AI 칼로리 예측": "🤖", "개인 맞춤 운동 추천": "🎯", "부위별 운동량 분석": "💪",
    "운동기록 관리": "📝", "주간 운동 리포트": "📅"
}
menu = st.sidebar.radio("메뉴 선택", list(MENU_ICONS),
    format_func=lambda name: f"{MENU_ICONS[name]}  {name}")
st.sidebar.divider()
st.sidebar.caption("FitProgress AI · Version 1.0")
st.sidebar.caption("머신러닝 예측 · 운동 데이터 분석")

def show_chart(fig, **kwargs):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0E1117",
        plot_bgcolor="#1C2333", font=dict(color="#F8FAFC"),
        margin=dict(l=20, r=20, t=55, b=35), legend_title_text="")
    fig.update_xaxes(gridcolor="#334155", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#334155", zerolinecolor="#334155")
    # 날짜 축은 일 단위로 표시하고 단일 기록도 읽기 쉽게 처리
    if fig.layout.xaxis.title.text == "날짜":
        dates = pd.to_datetime([x for trace in fig.data for x in trace.x])
        if len(dates):
            start, end = dates.min(), dates.max()
            fig.update_xaxes(type="date", tickformat="%m/%d", dtick=max(1, (end-start).days // 7 + 1)*86400000)
            if start == end:
                fig.update_xaxes(range=[start-pd.Timedelta(days=1), end+pd.Timedelta(days=1)])
    if fig.layout.yaxis.title.text in ("세트수", "기록수"):
        fig.update_yaxes(dtick=1 if max((max(trace.y) for trace in fig.data if len(trace.y)), default=0) <= 12 else None, tickformat="d", rangemode="tozero")
    palette = ["#A3E635", "#38BDF8", "#FBBF24", "#A78BFA", "#FB7185", "#2DD4BF"]
    for i, trace in enumerate(fig.data):
        color = palette[i % len(palette)]
        if trace.type == "scatter":
            trace.update(line=dict(color=color, width=3), marker=dict(color=color, size=8))
        elif trace.type == "bar":
            trace.update(marker_color=color)
    st.plotly_chart(fig, **kwargs)

df = load_records()


# =====================================
# 4. 대시보드
# =====================================

if menu == "대시보드":
    st.markdown("""
    <div class="fit-hero"><div class="fit-kicker">PERFORMANCE OVERVIEW</div>
    <h1>나의 운동 대시보드</h1><p>기록하고, 분석하고, 성장하세요. FitProgress AI</p></div>
    """, unsafe_allow_html=True)
    cols = st.columns(4)
    cols[0].metric("운동 일수", f"{df['날짜'].nunique()}일")
    cols[1].metric("누적 운동 볼륨", f"{df['운동볼륨'].sum():,.0f} kg")
    cols[2].metric("총 운동 세트", f"{df['세트수'].sum():,.0f}세트")
    cols[3].metric("운동 종류", f"{df['운동종류'].nunique()}개")
    if df.empty:
        st.info("아직 저장된 운동기록이 없습니다. 운동기록 입력 메뉴에서 첫 기록을 추가해 보세요.")
    else:
        st.subheader("운동 성과 한눈에 보기")
        left, right = st.columns([3, 2])
        with left:
            daily = df.groupby("날짜", as_index=False)["운동볼륨"].sum().sort_values("날짜").tail(14)
            fig = px.line(daily, x="날짜", y="운동볼륨", markers=True, title="최근 14개 운동일 볼륨 추이", labels={"운동볼륨":"운동 볼륨 (kg)"})
            fig.update_layout(height=340)
            show_chart(fig, use_container_width=True)
        with right:
            parts = df.groupby("운동부위")["세트수"].sum().reindex(list(EXERCISES), fill_value=0).reset_index()
            fig = px.bar(parts, x="운동부위", y="세트수", title="누적 부위별 세트 수")
            fig.update_layout(height=340)
            show_chart(fig, use_container_width=True)
        st.caption("볼륨은 중량 × 반복횟수 × 세트 수이며, 시간 기반 운동은 별도 분석이 필요합니다.")
        st.subheader("최근 운동기록")
        recent = workout_summary(df).head(10).copy()
        recent["날짜"] = recent["날짜"].dt.strftime("%Y-%m-%d")
        st.dataframe(recent, use_container_width=True, hide_index=True,
                     column_config={"최고중량": st.column_config.NumberColumn("최고 중량 (kg)", format="%.1f"),
                                    "운동볼륨": st.column_config.NumberColumn("총 볼륨 (kg)", format="%.0f"),
                                    "추정1RM": st.column_config.NumberColumn("최대 추정 1RM (kg)", format="%.1f")})
        st.caption("최근 10개 날짜·종목별 요약 · 세트별 상세 기록은 운동기록 관리에서 확인하세요.")


# =====================================
# 5. 운동기록 입력
# =====================================

elif menu == "운동기록 입력":

    st.header("🏋️ 운동기록 입력")
    st.caption("운동을 선택하고 세트별 중량과 반복횟수를 한 번에 저장하세요.")
    with st.expander("➕ 새로운 운동 종목 추가"):
        with st.form("add_custom_exercise", clear_on_submit=True):
            custom_part = st.selectbox("추가할 운동 부위", list(EXERCISES))
            custom_name = st.text_input("새 운동 이름", placeholder="예: 해머스트렝스 로우", max_chars=60)
            add_exercise = st.form_submit_button("운동 종목 추가", disabled=custom_exercises is None)
        if add_exercise:
            name = " ".join(custom_name.split())
            normalized = name.replace(" ", "").casefold()
            if not name:
                st.warning("운동 이름을 입력해 주세요.")
            elif any(normalized == n.replace(" ", "").casefold() for names in EXERCISES.values() for n in names):
                st.warning("이미 등록된 운동 종목입니다.")
            else:
                updated = {k: list(v) for k, v in custom_exercises.items()}
                updated.setdefault(custom_part, []).append(name)
                try:
                    temp = CUSTOM_FILE.with_suffix(".tmp")
                    temp.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
                    temp.replace(CUSTOM_FILE)
                except OSError:
                    st.error("운동 종목을 저장하지 못했습니다. 폴더 권한을 확인해 주세요.")
                else:
                    EXERCISES[custom_part].append(name)
                    st.success(f"{custom_part}에 '{name}' 종목을 추가했습니다.")

    workout_date = st.date_input("운동 날짜", value=date.today(), max_value=date.today())
    c1, c2 = st.columns(2)
    with c1:
        body_part = st.selectbox("운동 부위", list(EXERCISES.keys()))
    with c2:
        exercise = st.selectbox("운동 종류", EXERCISES[body_part])

    mode = st.radio("입력 방식", ["세트별 입력", "동일 중량·반복 일괄 입력"], horizontal=True)
    rows = []
    if mode == "세트별 입력":
        count = st.number_input("총 세트 수", min_value=1, max_value=30, value=3, step=1)
        st.subheader("세트별 운동기록")
        for i in range(int(count)):
            label, cw, cr = st.columns([1, 3, 3])
            label.write(f"**SET {i+1}**")
            with cw:
                w = st.number_input("중량 (kg)", min_value=0.0, value=60.0, step=2.5, key=f"set_w_{exercise}_{i}")
            with cr:
                r = st.number_input("반복횟수", min_value=1, value=8, step=1, key=f"set_r_{exercise}_{i}")
            rows.append((w, r, 1))
    else:
        cw, cr, cs = st.columns(3)
        with cw:
            w = st.number_input("중량 (kg)", min_value=0.0, value=60.0, step=2.5)
        with cr:
            r = st.number_input("반복횟수", min_value=1, value=8, step=1)
        with cs:
            n = st.number_input("세트 수", min_value=1, value=3, step=1)
        rows.append((w, r, n))

    records = [{"날짜": workout_date.isoformat(), "운동부위": body_part,
                "운동종류": exercise, "중량": w, "반복횟수": r, "세트수": n,
                "운동볼륨": w*r*n, "추정1RM": w*(1+r/30) if w>0 and r<=10 else None}
               for w,r,n in rows]
    volume = sum(x["운동볼륨"] for x in records)
    rms = [x["추정1RM"] for x in records if x["추정1RM"] is not None]
    st.divider()
    a, b, c = st.columns(3)
    a.metric("총 세트 수", sum(x["세트수"] for x in records))
    b.metric("총 운동 볼륨", f"{volume:,.1f} kg")
    c.metric("최고 추정 1RM", f"{max(rms):.1f} kg" if rms else "계산 불가")
    st.caption("추정 1RM은 중량이 양수이고 반복횟수가 10회 이하인 세트만 계산합니다.")
    if st.button("전체 운동기록 저장하기", type="primary", use_container_width=True):
        combined = pd.concat([load_records(), pd.DataFrame(records)], ignore_index=True)
        combined.to_csv(DATA_FILE, index=False, encoding="utf-8-sig")
        st.success(f"{exercise} 운동 {sum(x['세트수'] for x in records)}세트를 저장했습니다.")


# =====================================
# 6. 운동 성장 분석
# =====================================

elif menu == "운동 성장 분석":

    st.header("📈 운동 성장 분석")

    if df.empty:
        st.warning("분석할 운동기록이 없습니다.")

    else:
        selected_exercise = st.selectbox(
            "분석할 운동 선택",
            sorted(df["운동종류"].unique())
        )

        filtered = df[
            df["운동종류"] == selected_exercise
        ].copy()

        filtered = filtered.sort_values("날짜")

        st.subheader("운동 볼륨 변화")

        daily_volume = (
            filtered.groupby("날짜", as_index=False)["운동볼륨"]
            .sum()
        )

        fig_volume = px.line(
            daily_volume,
            x="날짜",
            y="운동볼륨",
            markers=True,
            title=f"{selected_exercise} 운동 볼륨 변화"
        )

        show_chart(fig_volume, use_container_width=True)

        rm_data = filtered.dropna(subset=["추정1RM"])

        if not rm_data.empty:

            st.subheader("추정 1RM 변화")

            daily_rm = (
                rm_data.groupby("날짜", as_index=False)["추정1RM"]
                .max()
            )

            fig_rm = px.line(
                daily_rm,
                x="날짜",
                y="추정1RM",
                markers=True,
                title=f"{selected_exercise} 추정 1RM 변화"
            )

            show_chart(fig_rm, use_container_width=True)

        else:
            st.info("현재 운동에는 표시할 추정 1RM 기록이 없습니다.")

        st.subheader("날짜별 운동 성과")
        st.caption("날짜별 총 세트, 최고 중량, 운동 볼륨 및 추정 1RM을 비교하고 상세 기록을 펼쳐 확인하세요.")
        summary = (filtered.groupby(filtered["날짜"].dt.date)
                   .agg(총세트=("세트수", "sum"), 최고중량=("중량", "max"),
                        총볼륨=("운동볼륨", "sum"), 최고추정1RM=("추정1RM", "max"))
                   .sort_index(ascending=False).reset_index())
        summary["날짜"] = summary["날짜"].astype(str)
        st.dataframe(summary.round(1), hide_index=True, use_container_width=True)

        st.subheader("세트별 상세 운동기록")
        for day, group in reversed(list(filtered.groupby(filtered["날짜"].dt.date, sort=True))):
            total_sets = int(group["세트수"].sum())
            total_volume = group["운동볼륨"].sum()
            with st.expander(f"{day} | {total_sets}세트 | 볼륨 {total_volume:,.1f} kg"):
                detail = group[["중량", "반복횟수", "세트수", "운동볼륨", "추정1RM"]].copy().reset_index(drop=True)
                detail.insert(0, "기록", range(1, len(detail)+1))
                st.dataframe(detail.round(1), hide_index=True, use_container_width=True)
        st.caption("일괄 입력한 여러 세트는 한 기록으로 표시됩니다. 추정 1RM이 없는 기록은 빈 값으로 표시됩니다.")

# =====================================
# 7. AI 칼로리 예측
# =====================================

elif menu == "AI 칼로리 예측":

    st.header("🤖 AI 칼로리 소모량 예측")

    st.write(
        "운동 조건을 입력하면 머신러닝 모델이 "
        "예상 칼로리 소모량을 계산합니다."
    )

    model_path = Path(__file__).parent / "calorie_model.pkl"

    if not model_path.exists():
        st.error("학습된 AI 모델 파일을 찾을 수 없습니다.")

    else:
        @st.cache_resource
        def load_ai_model():
            return joblib.load(model_path)

        model = load_ai_model()

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "나이",
                min_value=10,
                max_value=100,
                value=24
            )

            gender = st.selectbox(
                "성별",
                ["Male", "Female"]
            )

            weight = st.number_input(
                "체중 (kg)",
                min_value=20.0,
                max_value=250.0,
                value=80.0
            )

        with col2:
            height = st.number_input(
                "키 (cm)",
                min_value=100.0,
                max_value=230.0,
                value=180.0
            )

            workout_type = st.selectbox(
                "운동 유형",
                ["Strength", "Cardio", "HIIT", "Yoga"]
            )

            duration = st.number_input(
                "운동시간 (분)",
                min_value=10,
                max_value=240,
                value=60
            )

        if st.button("AI 칼로리 예측하기"):

            input_data = pd.DataFrame([{
                "Age": age,
                "Gender": gender,
                "Weight (kg)": weight,
                "Height (m)": height / 100,
                "Workout_Type": workout_type,
                "Session_Duration (hours)": duration / 60
            }])

            prediction = model.predict(input_data)[0]

            prediction = max(0, prediction)

            st.success("AI 예측 완료!")
            st.caption("MACHINE LEARNING · CALORIE ESTIMATION")

            st.metric(
                "예상 칼로리 소모량",
                f"{prediction:.0f} kcal"
            )

            st.caption(
                "공개 운동 데이터셋으로 학습한 머신러닝 모델의 "
                "추정값입니다. 실제 칼로리 소모량과 차이가 "
                "있을 수 있습니다."
            )

# =====================================
# 8. 개인 맞춤 운동 추천
# =====================================

elif menu == "개인 맞춤 운동 추천":

    st.header("🎯 개인 맞춤 운동 추천")
    st.write("최근 운동기록을 바탕으로 다음 운동 목표를 제안합니다.")

    if df.empty:
        st.warning("먼저 운동기록을 입력해 주세요.")

    else:
        available = sorted(df["운동종류"].dropna().unique())

        selected = st.selectbox(
            "추천받을 운동",
            available
        )

        history = df[
            df["운동종류"] == selected
        ].copy()

        history["날짜"] = pd.to_datetime(
            history["날짜"], format="mixed"
        )

        history = history.sort_values("날짜")

        # 기록은 날짜별로 가장 높은 추정 1RM을 대표값으로 사용
        valid = history[
            (history["중량"] > 0) &
            (history["반복횟수"] >= 1) &
            (history["반복횟수"] <= 10)
        ].copy()

        weighted_history = history[
            history["중량"] > 0
        ].copy()

        if weighted_history.empty:
            st.info(
                "중량 기반 운동 추천을 위해 "
                "중량 운동기록이 필요합니다."
            )

        else:
            daily = (
                valid.groupby("날짜", as_index=False)
                .agg({"추정1RM": "max"})
                .sort_values("날짜")
            )

            latest_day = weighted_history["날짜"].max()
            candidates = weighted_history[weighted_history["날짜"] == latest_day]
            # 최근 운동일의 가장 무거운 세트, 동률이면 반복횟수가 높은 세트
            latest = candidates.sort_values(["중량", "반복횟수"], kind="stable").iloc[-1]
            current_weight = float(latest["중량"])
            current_reps = int(latest["반복횟수"])

            st.subheader("최근 운동일 대표 세트")
            st.caption("최근 운동일의 최고 중량 세트 기준 (동률이면 반복횟수가 높은 세트). 체감 난이도도 이 세트를 기준으로 선택하세요.")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "대표 세트 중량",
                    f"{current_weight:g} kg"
                )

            with col2:
                st.metric(
                    "대표 세트 반복횟수",
                    f"{current_reps}회"
                )

            with col3:

                if daily.empty:
                    st.metric(
                        "최근 추정 1RM",
                        "계산 불가"
                    )

                else:
                    st.metric(
                        "최근 추정 1RM",
                        f"{daily.iloc[-1]['추정1RM']:.1f} kg"
                    )
            st.divider()
            st.caption("다음 운동 목표 · 최근 기록 기반")

            # 보수적인 규칙 기반 추천
            # 8회 미만이면 반복횟수 증가를 우선
            # 8회 이상이면 같은 조건 유지 또는 소폭 증량 제안

            recommended_weight = current_weight
            recommended_reps = current_reps + 1

               
            st.subheader("운동 목표 설정")

            target_range = st.selectbox(
                "목표 반복횟수 범위",
                ["4~6회", "6~8회", "8~10회", "10~12회"],
                index=2
            )

            target_min, target_max = map(
                int,
                target_range.replace("회", "").split("~")
            )

            difficulty = st.radio(
                "최근 운동의 체감 난이도",
                [
                    "여유 있음",
                    "적당함",
                    "매우 힘듦"
                ],
                index=1
            )

            increment = st.selectbox(
                "가능한 증량 단위 (kg)",
                [0.5, 1.0, 2.5, 5.0],
                index=2
            )

            recommended_weight = current_weight
            recommended_reps = current_reps

            if difficulty == "매우 힘듦":

                recommended_reps = max(
                    1, current_reps - 1
                )

                reason = (
                    "체감 난이도가 높으므로 반복횟수를 "
                    "줄이고 회복 상태를 확인하세요. "
                    "필요하다면 중량도 낮추세요."
                )

            elif difficulty == "여유 있음":

                if current_reps >= target_max:

                    recommended_weight = (
                        current_weight + increment
                    )

                    recommended_reps = target_min

                    reason = (
                        "목표 반복횟수 상한에 도달했고 "
                        "운동 수행에 여유가 있으므로 "
                        "소폭 증량을 제안합니다."
                    )

                else:

                    recommended_reps = current_reps + 1

                    reason = (
                        "현재 중량을 유지하면서 "
                        "반복횟수를 1회 늘리는 것을 "
                        "목표로 제안합니다."
                    )

            else:

                reason = (
                    "현재 중량과 반복횟수를 유지하면서 "
                    "안정적인 운동 수행을 목표로 하세요."
                )

              
            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "추천 중량",
                    f"{recommended_weight:g} kg"
                )

            with col2:
                st.metric(
                    "추천 반복횟수",
                    f"{recommended_reps}회"
                )

            st.success(reason)
            st.caption("RULE-BASED · PERSONAL TRAINING TARGET")

            if len(daily) >= 2:
                previous_rm = daily.iloc[-2]["추정1RM"]
                latest_rm = daily.iloc[-1]["추정1RM"]

                change = latest_rm - previous_rm

                if change > 0:
                    st.info(
                        f"최근 두 운동일의 대표 추정 1RM이 "
                        f"{change:.1f} kg 증가했습니다."
                    )
                elif change < 0:
                    st.info(
                        "최근 추정 1RM이 감소했습니다. "
                        "회복 상태와 운동 강도를 확인해 보세요."
                    )
                else:
                    st.info(
                        "최근 추정 1RM이 유지되고 있습니다."
                    )

            st.caption(
                "이 추천은 최근 기록을 활용한 규칙 기반 "
                "참고 목표입니다. 운동 자세, 피로도, "
                "통증 및 개인별 회복 상태는 반영하지 않습니다."
            )


# =====================================
# 9. 부위별 운동량 분석
# =====================================

elif menu == "부위별 운동량 분석":

    st.header("📊 부위별 운동량 분석")

    if df.empty:
        st.warning("분석할 운동기록이 없습니다.")

    else:
        part_summary = (
            df.groupby("운동부위", as_index=False)
            .agg(
                총볼륨=("운동볼륨", "sum"),
                기록수=("운동종류", "count"),
                운동종류수=("운동종류", "nunique")
            )
        )

        st.subheader("부위별 누적 운동 볼륨")

        fig_volume = px.bar(
            part_summary,
            x="운동부위",
            y="총볼륨",
            color="운동부위",
            title="부위별 총 운동 볼륨 (kg)"
        )

        show_chart(
            fig_volume,
            use_container_width=True
        )

        st.subheader("부위별 기록 횟수")

        fig_count = px.bar(
            part_summary,
            x="운동부위",
            y="기록수",
            color="운동부위",
            title="부위별 운동기록 개수"
        )

        show_chart(
            fig_count,
            use_container_width=True
        )

        st.subheader("운동 부위별 상세 분석")

        st.dataframe(
            part_summary,
            use_container_width=True,
            hide_index=True
        )

        top_part = part_summary.loc[
            part_summary["총볼륨"].idxmax(),
            "운동부위"
        ]

        st.info(
            f"현재 기록에서 누적 운동 볼륨이 "
            f"가장 높은 부위는 '{top_part}'입니다."
        )

        st.caption(
            "운동 볼륨은 중량 × 반복횟수 × 세트 수로 "
            "계산합니다. 운동별 기구 특성과 운동 난도가 "
            "다르므로 볼륨만으로 부위별 훈련의 "
            "충분성을 판단할 수는 없습니다. "
            "체중 운동 및 시간 기반 운동은 별도 "
            "분석 방식이 필요합니다."
        )

# =====================================
# 10. 운동기록 수정 및 삭제
# =====================================

elif menu == "운동기록 관리":

    st.header("📝 운동기록 관리")
    st.write("저장된 운동기록을 수정하거나 삭제할 수 있습니다.")

    if df.empty:
        st.info("저장된 운동기록이 없습니다.")

    else:
        records = df.copy().reset_index(drop=True)

        st.subheader("운동기록 조회")
        days = sorted(records["날짜"].dt.date.unique(), reverse=True)
        f1, f2 = st.columns(2)
        with f1:
            chosen_day = st.selectbox("조회 날짜", [None] + days,
                format_func=lambda d: "전체 날짜" if d is None else d.strftime("%Y-%m-%d"))
        with f2:
            chosen_part = st.selectbox("운동 부위", ["전체"] + sorted(records["운동부위"].unique().tolist()))
        visible = records.copy()
        if chosen_day is not None:
            visible = visible[visible["날짜"].dt.date == chosen_day]
        if chosen_part != "전체":
            visible = visible[visible["운동부위"] == chosen_part]
        if visible.empty:
            st.info("선택한 조건에 해당하는 운동기록이 없습니다.")
            st.stop()
        visible = visible.sort_values("날짜", ascending=False, kind="stable")
        st.caption(f"{visible['날짜'].dt.date.nunique()}일 · 총 {visible['세트수'].sum():g}세트 · 총 볼륨 {visible['운동볼륨'].sum():,.0f} kg")
        if "manage_notice" in st.session_state:
            st.success(st.session_state.pop("manage_notice"))
        for day, daily in visible.groupby(visible["날짜"].dt.date, sort=False):
            st.markdown(f"### {day:%Y-%m-%d}")
            for (part, exercise), group in daily.groupby(["운동부위", "운동종류"], sort=False):
                # Preserve the original CSV row indices for safe updates.
                ids = group.index.tolist()
                key = f"manage_{st.session_state.get('manage_revision', 0)}_{day}_{part}_{exercise}_{ids}"
                with st.expander(f"{part} · {exercise} | {group['세트수'].sum():g}세트 | 최고 {group['중량'].max():g} kg | 볼륨 {group['운동볼륨'].sum():,.0f} kg"):
                    detail = group[["중량", "반복횟수", "세트수", "운동볼륨", "추정1RM"]].copy().reset_index(drop=True)
                    detail.insert(0, "기록", range(1, len(detail)+1))
                    detail.insert(0, "삭제", False)
                    st.caption("중량·반복횟수·세트수를 직접 수정하거나 삭제할 행을 체크하세요. 일괄 입력 기록은 한 행에 여러 세트가 포함됩니다.")
                    with st.form(key):
                        edited = st.data_editor(detail, key=key+"_editor", hide_index=True,
                            use_container_width=True, num_rows="fixed",
                            disabled=["기록", "운동볼륨", "추정1RM"],
                            column_config={
                                "삭제": st.column_config.CheckboxColumn("삭제"),
                                "중량": st.column_config.NumberColumn("중량 (kg)", min_value=0.0, step=0.5, required=True),
                                "반복횟수": st.column_config.NumberColumn("반복횟수", min_value=1, step=1, required=True),
                                "세트수": st.column_config.NumberColumn("세트수", min_value=1, step=1, required=True),
                                "운동볼륨": st.column_config.NumberColumn("기존 볼륨 (kg)", format="%.0f"),
                                "추정1RM": st.column_config.NumberColumn("기존 추정 1RM (kg)", format="%.1f")})
                        new_date = st.date_input("운동 날짜 (이 종목 전체)", value=day, max_value=date.today(), key=key+"_date")
                        delete_all = st.checkbox("이 날짜의 이 운동 기록 전체 삭제", key=key+"_all")
                        confirm = st.checkbox("체크한 기록의 삭제를 확인합니다", key=key+"_confirm")
                        submit = st.form_submit_button("변경사항 저장", type="primary")
                    if submit:
                        remove = [idx for pos, idx in enumerate(ids) if delete_all or bool(edited.iloc[pos]["삭제"])]
                        if remove and not confirm:
                            st.error("삭제 확인에 체크한 후 저장해 주세요.")
                        else:
                            updated = records.copy()
                            valid = True
                            for pos, idx in enumerate(ids):
                                if idx in remove:
                                    continue
                                row = edited.iloc[pos]
                                try:
                                    w, r, n = float(row["중량"]), float(row["반복횟수"]), float(row["세트수"])
                                    if not all(np.isfinite(v) for v in (w,r,n)) or w < 0 or r < 1 or n < 1 or not r.is_integer() or not n.is_integer():
                                        raise ValueError()
                                except (ValueError, TypeError):
                                    valid = False
                                    break
                                updated.loc[idx, ["중량", "반복횟수", "세트수", "운동볼륨", "추정1RM"]] = [w, int(r), int(n), w*r*n, w*(1+r/30) if w>0 and r<=10 else np.nan]
                                updated.loc[idx, "날짜"] = pd.Timestamp(new_date)
                            if not valid:
                                st.error("중량은 0 이상, 반복횟수와 세트수는 양의 정수로 입력해 주세요.")
                            else:
                                updated.drop(index=remove).to_csv(DATA_FILE, index=False, encoding="utf-8-sig")
                                st.session_state["manage_notice"] = f"변경사항을 저장했습니다. 삭제된 기록: {len(remove)}개"
                                # Reset editor widget identity after saving, even if row indices are reused.
                                st.session_state["manage_revision"] = st.session_state.get("manage_revision", 0) + 1
                                st.rerun()

# =====================================
# 11. 주간 운동 성과 리포트
# =====================================

elif menu == "주간 운동 리포트":

    st.header("📋 주간 운동 성과 리포트")
    st.write(
        "주간 운동기록을 종합적으로 분석합니다."
    )

    if df.empty:
        st.info("먼저 운동기록을 입력해 주세요.")

    else:

        report = df.copy()

        report["날짜"] = pd.to_datetime(
            report["날짜"], format="mixed"
        ).dt.normalize()

        # 분석할 주간 선택
        selected_date = st.date_input(
            "분석할 주간의 날짜 선택",
            value=date.today()
        )

        selected_date = pd.Timestamp(selected_date)

        week_start = selected_date - pd.Timedelta(
            days=selected_date.weekday()
        )

        week_end = week_start + pd.Timedelta(days=6)

        prev_start = week_start - pd.Timedelta(days=7)
        prev_end = week_start - pd.Timedelta(days=1)

        st.subheader(
            f"{week_start:%Y.%m.%d} ~ "
            f"{week_end:%Y.%m.%d}"
        )

        # 선택한 주간과 이전 주간 데이터
        current = report[
            (report["날짜"] >= week_start) &
            (report["날짜"] <= week_end)
        ].copy()

        previous = report[
            (report["날짜"] >= prev_start) &
            (report["날짜"] <= prev_end)
        ].copy()

        if current.empty:

            st.warning(
                "선택한 주간에 운동기록이 없습니다. "
                "다른 날짜를 선택해 주세요."
            )

        else:

            # 주요 지표 계산
            current_days = current["날짜"].nunique()
            previous_days = previous["날짜"].nunique()

            current_volume = current["운동볼륨"].sum()
            previous_volume = previous["운동볼륨"].sum()

            total_sets = current["세트수"].sum()

            exercise_count = current[
                "운동종류"
            ].nunique()

            if previous_volume > 0:

                volume_change = (
                    (current_volume - previous_volume)
                    / previous_volume * 100
                )

                volume_delta = (
                    f"{volume_change:+.1f}%"
                )

            else:

                volume_change = None
                volume_delta = None

            # 주간 핵심 지표
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "주간 운동일",
                    f"{current_days}일",
                    delta=f"{current_days - previous_days:+d}일",
                    delta_color="off"
                )

            with col2:
                st.metric(
                    "주간 운동 볼륨",
                    f"{current_volume:,.0f} kg",
                    delta=volume_delta,
                    delta_color="off"
                )

            with col3:
                st.metric(
                    "총 운동 세트",
                    f"{total_sets:,.0f}세트"
                )

            with col4:
                st.metric(
                    "운동 종류",
                    f"{exercise_count}개"
                )

            st.divider()

            # 부위별 세트 수 분석
            st.subheader("부위별 주간 운동량")

            part_sets = (
                current.groupby("운동부위")["세트수"]
                .sum()
                .reindex(
                    list(EXERCISES.keys()),
                    fill_value=0
                )
                .reset_index()
            )

            fig_sets = px.bar(
                part_sets,
                x="운동부위",
                y="세트수",
                color="운동부위",
                title="부위별 주간 운동 세트 수",
                text_auto=True
            )

            show_chart(
                fig_sets,
                use_container_width=True
            )

            # 일별 운동 볼륨
            st.subheader("일별 운동 볼륨 변화")

            all_dates = pd.date_range(
                week_start,
                week_end
            )

            daily = (
                current.groupby("날짜")["운동볼륨"]
                .sum()
                .reindex(all_dates, fill_value=0)
                .rename_axis("날짜")
                .reset_index()
            )

            fig_daily = px.line(
                daily,
                x="날짜",
                y="운동볼륨",
                markers=True,
                title="주간 일별 운동 볼륨"
            )

            show_chart(
                fig_daily,
                use_container_width=True
            )

            # 운동별 추정 1RM 비교
            st.subheader("운동별 성장 분석")

            current_rm = (
                current.dropna(subset=["추정1RM"])
                .groupby("운동종류")["추정1RM"]
                .max()
                .rename("이번 주 최고 추정 1RM")
            )

            previous_rm = (
                previous.dropna(subset=["추정1RM"])
                .groupby("운동종류")["추정1RM"]
                .max()
                .rename("지난 주 최고 추정 1RM")
            )

            growth = pd.concat(
                [previous_rm, current_rm],
                axis=1
            ).dropna()

            growth = growth[
                growth["지난 주 최고 추정 1RM"] > 0
            ].copy()

            if not growth.empty:

                growth["성장률 (%)"] = (
                    (
                        growth["이번 주 최고 추정 1RM"]
                        - growth["지난 주 최고 추정 1RM"]
                    )
                    / growth["지난 주 최고 추정 1RM"]
                    * 100
                )

                st.dataframe(
                    growth.round(2).reset_index(),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "성장률을 비교하려면 두 주에 걸쳐 "
                    "동일한 운동의 추정 1RM 기록이 필요합니다."
                )

            # 자동 분석 결과
            st.divider()
            st.subheader("💡 주간 자동 분석 결과")

            st.write(
                f"이번 주에는 총 {current_days}일 동안 "
                f"{exercise_count}종류의 운동을 수행했습니다."
            )

            st.write(
                f"총 운동 세트 수는 {total_sets:,.0f}세트이며, "
                f"누적 운동 볼륨은 "
                f"{current_volume:,.0f}kg입니다."
            )

            if volume_change is not None:

                if volume_change > 0:

                    st.info(
                        f"지난 주보다 운동 볼륨이 "
                        f"{volume_change:.1f}% 증가했습니다."
                    )

                elif volume_change < 0:

                    st.info(
                        f"지난 주보다 운동 볼륨이 "
                        f"{abs(volume_change):.1f}% 감소했습니다."
                    )

                else:

                    st.info(
                        "지난 주와 운동 볼륨이 동일합니다."
                    )

            else:

                st.info(
                    "지난 주 비교에 필요한 "
                    "중량 운동기록이 부족합니다."
                )

            max_sets = part_sets["세트수"].max()

            top_parts = part_sets.loc[
                part_sets["세트수"] == max_sets,
                "운동부위"
            ].tolist()

            st.write(
                "가장 많은 운동 세트를 기록한 부위: "
                + ", ".join(top_parts)
            )

            st.caption(
                "운동량 증감이 반드시 운동 성과의 "
                "향상이나 저하를 의미하지는 않습니다. "
                "추정 1RM은 실제 최대 근력과 차이가 "
                "있을 수 있습니다. 진행 중인 주간은 "
                "완료된 이전 주간과 비교할 때 "
                "해석에 주의해야 합니다."
            )

            # 주간 운동기록 다운로드
            st.divider()

            csv_data = current.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label="📥 주간 운동기록 다운로드",
                data=csv_data,
                file_name=(
                    f"weekly_report_"
                    f"{week_start:%Y%m%d}.csv"
                ),
                mime="text/csv"
            )
