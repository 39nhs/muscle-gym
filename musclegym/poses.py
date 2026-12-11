"""자세 라이브러리 + 운동(반복) / 기술(버티기) 정의.

자세는 '양쪽 공통' 키(예: elbow=90)와 한쪽 전용 키(elbow_r=…)로 쓴다. 단위는 도(deg).
모델 관절 규약 (OpenSim 계열):
  shoulder_elv 0~180 거상, elv_angle 0=옆(외전) 90=앞(굴곡) -90=뒤(신전)
  elbow_flexion 0~130,  hip_flexion +앞,  knee_angle +굽힘,  ankle_angle +배측굴곡
  flex_extension(척추) 음수=앞으로 숙임
루트 방향: pitch +90 = 엎드린 수평(머리 앞쪽), -90 = 누운 수평, 180 = 물구나무; roll = 옆으로 눕기.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ALIAS = {
    "shoulder_elv": ["shoulder_elv_r", "shoulder_elv_l"],
    "elv_angle": ["elv_angle_r", "elv_angle_l"],
    "shoulder_rot": ["shoulder_rot_r", "shoulder_rot_l"],
    "elbow": ["elbow_flexion_r", "elbow_flexion_l"],
    "pro_sup": ["pro_sup_r", "pro_sup_l"],
    "wrist": ["flexion_r", "flexion_l"],
    "wrist_dev": ["deviation_r", "deviation_l"],
    "hip": ["hip_flexion_r", "hip_flexion_l"],
    "hip_add": ["hip_adduction_r", "hip_adduction_l"],
    "hip_rot": ["hip_rotation_r", "hip_rotation_l"],
    "knee": ["knee_angle_r", "knee_angle_l"],
    "ankle": ["ankle_angle_r", "ankle_angle_l"],
    "spine": ["flex_extension"],
    "spine_lat": ["lat_bending"],
    "spine_rot": ["axial_rotation"],
}
SIDE_ALIAS = {
    "shoulder_elv": "shoulder_elv", "elv_angle": "elv_angle", "shoulder_rot": "shoulder_rot",
    "elbow": "elbow_flexion", "pro_sup": "pro_sup", "wrist": "flexion", "hip": "hip_flexion",
    "hip_add": "hip_adduction", "hip_rot": "hip_rotation", "knee": "knee_angle", "ankle": "ankle_angle",
}

FIST = {  # 봉을 쥔 손가락
    "mcp2_flexion": 70, "pm2_flexion": 80, "md2_flexion": 50,
    "mcp3_flexion": 70, "pm3_flexion": 80, "md3_flexion": 50,
    "mcp4_flexion": 70, "pm4_flexion": 80, "md4_flexion": 50,
    "mcp5_flexion": 70, "pm5_flexion": 80, "md5_flexion": 50,
}

ROOT_KEYS = ("pitch", "roll", "yaw")


def expand(pose: dict) -> dict:
    """사람이 쓰기 쉬운 키 → 실제 관절 이름(도)."""
    out = {}
    for k, v in pose.items():
        if k in ROOT_KEYS or k == "fist":
            continue
        if k in ALIAS:
            for j in ALIAS[k]:
                out.setdefault(j, v)
        elif k[-2:] in ("_r", "_l") and k[:-2] in SIDE_ALIAS:
            out[SIDE_ALIAS[k[:-2]] + k[-2:]] = v
        else:
            out[k] = v
    # 한쪽 전용 키가 공통 키를 덮어쓰도록 두 번째 패스
    for k, v in pose.items():
        if k[-2:] in ("_r", "_l") and k[:-2] in SIDE_ALIAS:
            out[SIDE_ALIAS[k[:-2]] + k[-2:]] = v
    if pose.get("fist", False):
        for j, v in FIST.items():
            for side in ("_r", "_l"):
                out[j + side] = v
    return out


def root_quat(pose: dict) -> np.ndarray:
    """pitch(측면축 x), roll(전방축 y), yaw(z) [deg] → 쿼터니언 (w,x,y,z)."""
    import mujoco
    p, r, y = (np.radians(pose.get(k, 0.0)) for k in ROOT_KEYS)
    qx = np.array([np.cos(p / 2), np.sin(p / 2), 0, 0])
    qy = np.array([np.cos(r / 2), 0, np.sin(r / 2), 0])
    qz = np.array([np.cos(y / 2), 0, 0, np.sin(y / 2)])
    t = np.zeros(4); out = np.zeros(4)
    mujoco.mju_mulQuat(t, qz, qx)
    mujoco.mju_mulQuat(out, t, qy)
    return out


# ---------------------------------------------------------------------------
P = dict  # 가독성
# pro_sup: + = 엎침(회내, 손바닥 아래), − = 뒤침(회외, 손바닥 위) — 손뼈 위치로 확인 (12-10). 컬·친업은 −80.
# 바벨·바 엎어 잡기 (오버핸드) = PRONE: 손가락뼈(2·5번 기절골) 방향으로 잰 결과 0 이면 대부분 해머 그립(엄지가 앞/위)이라
# 엄지가 몸 안쪽을 향하는 오버핸드가 되려면 +80 이 필요 (한계 90). 단, 매달린 자세(HANG: 팔 머리 위)는 0 이 이미 오버핸드.
PRONE = 80

STAND = P(shoulder_elv=6, elv_angle=0)
HANG = P(shoulder_elv=165, elv_angle=35, elbow=5, fist=True)
HANG_TOP = P(shoulder_elv=55, elv_angle=35, elbow=115, pro_sup=PRONE, fist=True, hip=10)
CHINUP_TOP = P(shoulder_elv=35, elv_angle=80, elbow=125, pro_sup=-80, fist=True, hip=10)
PUSH_TOP = P(pitch=74, shoulder_elv=74, elv_angle=80, elbow=0, wrist=-40, spine=0)
PUSH_BOT = P(pitch=84, shoulder_elv=25, elv_angle=60, elbow=95, wrist=-40)
DIP_TOP = P(shoulder_elv=12, elv_angle=-30, elbow=2, fist=True, knee=60, hip=10)
DIP_BOT = P(shoulder_elv=45, elv_angle=-80, elbow=95, fist=True, knee=60, hip=10, pitch=15)
SQUAT_TOP = P(shoulder_elv=80, elv_angle=90)
SQUAT_BOT = P(shoulder_elv=80, elv_angle=90, hip=85, knee=90, ankle=18, spine=-15)
PISTOL_TOP = P(shoulder_elv=80, elv_angle=90, hip_l=60, knee_l=0)
PISTOL_BOT = P(shoulder_elv=80, elv_angle=90, hip_r=110, knee_r=120, ankle_r=28, spine=-25, hip_l=95, knee_l=0)
LSIT = P(shoulder_elv=8, elv_angle=-20, elbow=0, wrist=-60, hip=92, knee=0, spine=-10)
PLANCHE_TUCK = P(pitch=80, shoulder_elv=40, elv_angle=85, elbow=0, wrist=-70, hip=125, knee=135, spine=-25)
PLANCHE = P(pitch=88, shoulder_elv=38, elv_angle=85, elbow=0, wrist=-70, hip=0, knee=0, spine=0)
FRONT_LEVER_TUCK = P(pitch=-75, shoulder_elv=80, elv_angle=90, elbow=0, pro_sup=PRONE, fist=True, hip=120, knee=130, spine=-20)
FRONT_LEVER = P(pitch=-90, shoulder_elv=85, elv_angle=90, elbow=0, pro_sup=PRONE, fist=True, hip=0, knee=0)
BACK_LEVER = P(pitch=90, shoulder_elv=80, elv_angle=-90, elbow=0, pro_sup=PRONE, fist=True, shoulder_rot=0)
HANDSTAND = P(pitch=180, shoulder_elv=172, elv_angle=90, elbow=0, wrist=-80, hip=0)
HUMAN_FLAG = P(roll=-90, shoulder_elv_r=150, elv_angle_r=0, shoulder_elv_l=35, elv_angle_l=0, elbow=0, fist=True)
IRON_CROSS = P(shoulder_elv=90, elv_angle=0, elbow=0, fist=True)
MU_PULL = P(shoulder_elv=40, elv_angle=60, elbow=125, pro_sup=PRONE, fist=True, hip=30)
MU_TRANS = P(shoulder_elv=30, elv_angle=-60, elbow=125, pro_sup=PRONE, fist=True, hip=30, pitch=20)
MU_TOP = P(shoulder_elv=10, elv_angle=-30, elbow=0, pro_sup=PRONE, fist=True, hip=10)
OA_PULL_TOP = P(shoulder_elv_r=40, elv_angle_r=40, elbow_r=125, pro_sup_r=PRONE, shoulder_elv_l=20, elv_angle_l=0, elbow_l=20, fist=True)
OA_HANG = P(shoulder_elv_r=165, elv_angle_r=35, elbow_r=5, shoulder_elv_l=20, elv_angle_l=0, elbow_l=20, fist=True)
OA_PUSH_TOP = P(pitch=74, shoulder_elv_r=74, elv_angle_r=80, elbow_r=0, wrist_r=-40, shoulder_elv_l=20, elv_angle_l=-60, elbow_l=90, hip_add=-15)
# 기구 운동 자세
BSQ_TOP = P(shoulder_elv=70, elv_angle=15, elbow=125, shoulder_rot=50, fist=True)
BSQ_BOT = P(shoulder_elv=70, elv_angle=15, elbow=125, shoulder_rot=50, fist=True, hip=75, knee=98, ankle=33, spine=-8)   # 하이바 패럴렐: 상체 ~35°
DL_TOP = P(shoulder_elv=8, elv_angle=60, elbow=0, pro_sup=PRONE, fist=True)
# 바닥에서 드는 데드리프트: 바(원판 반지름 22.5 cm)가 바닥에 있는 시작 자세 — 고관절 ~110°, 무릎 ~100°, 허리 약간 굽힘 (척추 전체 −15°)
DLF_BOT = P(shoulder_elv=50, elv_angle=70, elbow=0, pro_sup=PRONE, fist=True, hip=108, knee=100, ankle=22, spine=-15)   # 팔 면각 70°: 손이 무릎 바깥 (90° 면 팔뚝이 허벅지·정강이를 8 cm 파고듦; 75° 는 발끝을 벌린 스탠스에서 팔뚝-허벅지 3.7 cm 겹침)
DL_BOT = P(shoulder_elv=33, elv_angle=90, elbow=0, pro_sup=PRONE, fist=True, hip=75, knee=60, ankle=15, spine=-5)   # 허리 중립, 팔은 수직(바가 어깨 아래·발 중앙 위)
# 오버헤드 프레스 경로: 바 높이마다 (어깨 거상·팔꿈치) 정적 토크/근력 비율 최댓값이 가장 작은 자세를 격자 탐색으로 고름
# (사람도 가장 편한 경로를 택함). 결과는 실제 프레스와 같음 — 바는 머리 높이까지 어깨 앞 ~20 cm(전완이 거의 수직)로
# 올라가다가 머리 위에서 어깨 위로 돌아옴. 빈 바 20 kg 기준 최악 비율 ~0.4
OHP_BOT = P(shoulder_elv=55, elv_angle=85, elbow=135, pro_sup=PRONE, fist=True)
OHP_TOP = P(shoulder_elv=172, elv_angle=80, elbow=5, pro_sup=PRONE, fist=True)
OHP_MID = [P(shoulder_elv=e, elv_angle=a, elbow=b, pro_sup=PRONE, fist=True)
           for e, a, b in ((70, 85, 120), (95, 72, 105), (115, 66, 85), (135, 70, 70), (160, 78, 35))]
# 케이블 푸시다운 (높은 도르래): 위팔은 몸통 옆에 고정, 팔꿈치만 굽혔다 폄
PD_TOP = P(shoulder_elv=12, elv_angle=80, elbow=105, pro_sup=PRONE, fist=True, spine=-5)
PD_BOT = P(shoulder_elv=12, elv_angle=80, elbow=8, pro_sup=PRONE, fist=True, spine=-5)
# 랫 풀다운 (앉아서, 머리 위 도르래): 팔을 위로 뻗은 자세 → 바를 가슴 위쪽까지
LP_TOP = P(hip=90, knee=90, shoulder_elv=160, elv_angle=25, elbow=15, fist=True)
LP_BOT = P(hip=90, knee=90, shoulder_elv=55, elv_angle=20, elbow=115, pro_sup=PRONE, fist=True, spine=5)
# 시티드 케이블 로우: 앉아서 발은 발판, 다리 거의 폄. 팔을 앞으로 뻗은 자세 → 손을 배꼽 쪽으로 당김 (팔꿈치가 몸 뒤로)
SROW_FWD = P(hip=85, knee=20, ankle=5, shoulder_elv=80, elv_angle=88, elbow=5, fist=True, spine=-10)
SROW_BACK = P(hip=75, knee=20, ankle=5, shoulder_elv=15, elv_angle=88, elbow=100, fist=True, spine=8)   # 어깨 면각 고정(시상면) — 면각을 보간하면 특이점 통과
# 자전거 에르고미터: 안장에 앉아 상체 ~20° 숙임, 손은 핸들. 다리 각도는 크랭크 각도별 역기구학으로 덮어씀
BIKE = P(pitch=20, hip=60, knee=70, ankle=-5, shoulder_elv=45, elv_angle=85, elbow=25, fist=True, spine=-5)
# 벤치프레스: 벤치에 누움(pitch −90), 발은 바닥 (엉덩이 약간 굽힘, 무릎 ~85°)
BENCH_TOP = P(pitch=-90, hip=10, knee=85, shoulder_elv=88, elv_angle=88, elbow=0, pro_sup=PRONE, fist=True)
BENCH_BOT = P(pitch=-90, hip=10, knee=85, shoulder_elv=30, elv_angle=45, elbow=95, pro_sup=PRONE, fist=True)
BENCH_MID = []
# 프론트 스쿼트: 바를 쇄골·어깨 앞에 (팔꿈치 높이 들고 손가락으로 받침) — 상체가 가장 곧은 바벨 스쿼트
FSQ_TOP = P(shoulder_elv=85, elv_angle=95, elbow=140, shoulder_rot=0, pro_sup=PRONE, fist=True)
FSQ_BOT = P(shoulder_elv=85, elv_angle=95, elbow=140, shoulder_rot=0, pro_sup=PRONE, fist=True, hip=82, knee=105, ankle=36, spine=-4)
ROW_BOT = P(shoulder_elv=38, elv_angle=90, elbow=0, pro_sup=PRONE, fist=True, hip=50, knee=25, spine=-10)   # 상체 ~40° 힌지, 팔 수직 (바가 어깨 바로 아래)
ROW_TOP = P(shoulder_elv=20, elv_angle=60, elbow=105, pro_sup=PRONE, fist=True, hip=50, knee=25, spine=-10)
CURL_BOT = P(shoulder_elv=8, elv_angle=60, elbow=8, pro_sup=-80, fist=True)
CURL_TOP = P(shoulder_elv=12, elv_angle=60, elbow=125, pro_sup=-80, fist=True)
GOBLET_TOP = P(shoulder_elv=35, elv_angle=90, elbow=135, fist=True)
GOBLET_BOT = P(shoulder_elv=35, elv_angle=90, elbow=135, fist=True, hip=78, knee=105, ankle=36, spine=-8)   # 고블릿: 상체가 가장 곧음
FARMER = P(shoulder_elv=6, elv_angle=0, elbow=0, fist=True)
OA_PUSH_BOT = P(pitch=82, shoulder_elv_r=30, elv_angle_r=40, elbow_r=90, wrist_r=-40, shoulder_elv_l=20, elv_angle_l=-60, elbow_l=90, hip_add=-15)


@dataclass
class Activity:
    key: str
    name: str
    kind: str                     # "exercise"(반복) | "skill"(버티기)
    supports: tuple               # ("hand_r","hand_l","foot_r","foot_l") 중
    prop: str                     # floor | bar | parallettes | pole | rings | none
    frames: list                  # 자세 키프레임 (dict)
    period: float = 3.0           # 한 회 시간 (exercise)
    hold: float = 5.0             # 목표 버티기 시간 (skill)
    tol_deg: float = 15.0         # 자세 허용 오차
    unlock: str = ""             # 선행 기술
    desc: str = ""
    soft: tuple = ()              # 구속 때문에 순응해야 하는 관절(약하게 추종)
    target_reps: int = 8
    clearance: float = 0.05       # 바닥과의 최소 간격 (지지점이 손뿐일 때)
    stars: int = 1
    reflex: bool = False          # 실시간 균형 반사 사용 (플란체 계열에서 효과적)
    prebalance: bool = False      # 시작 시 키프레임 사전 균형 (무게중심을 지지점 위/아래로)
    equip: str = ""               # 기구 위치: back(바벨 등 위) / hands(양손 바벨·케틀벨) / db(양손 덤벨) / cable(케이블 머신)
    cable: tuple = ()             # 케이블: 시작 자세의 두 손 중앙 → 도르래 위치 (월드 m, -y = 몸 앞쪽)
    mvt: float = 0.3              # 최소 속도 역치 m/s (이 속도 아래면 1RM 근처, 속도 기반 훈련)
    ease: str = "cos"             # 반복 궤적 가감속: cos (코사인) | quintic (최소 저크, 시작·끝 가속도 0)


ACTIVITIES = [
    # ---- 운동 (근육 키우기) ----
    Activity("pushup", "푸시업", "exercise", ("hand_r", "hand_l", "foot_r", "foot_l"), "parallettes",
             [PUSH_TOP, PUSH_BOT], 2.6, soft=("shoulder_elv", "elv_angle", "shoulder_rot", "wrist", "ankle", "hip", "knee", "spine"),
             desc="가슴·삼두·전면 삼각근", stars=1),
    Activity("squat", "스쿼트", "exercise", ("foot_r", "foot_l"), "floor",
             [SQUAT_TOP, SQUAT_BOT], 3.0, desc="대퇴사두·둔근", stars=1),
    Activity("pullup", "풀업", "exercise", ("hand_r", "hand_l"), "bar",
             [HANG, HANG_TOP], 3.0, desc="광배근·이두·악력", clearance=0.25, stars=2),
    Activity("chinup", "친업", "exercise", ("hand_r", "hand_l"), "bar",
             [P(HANG, pro_sup=-80, elv_angle=80), CHINUP_TOP], 3.0, desc="이두·광배근", clearance=0.25, stars=2),
    Activity("dip", "딥스", "exercise", ("hand_r", "hand_l"), "parallettes",
             [DIP_TOP, DIP_BOT], 3.0, desc="삼두·가슴 하부", clearance=0.3, stars=2),
    Activity("legraise", "행잉 레그레이즈", "exercise", ("hand_r", "hand_l"), "bar",
             [HANG, P(HANG, hip=100, spine=-20)], 3.0, desc="복근·장요근", clearance=0.25, stars=2),
    Activity("lunge_pistol", "피스톨 스쿼트", "exercise", ("foot_r",), "floor",
             [PISTOL_TOP, PISTOL_BOT], 3.4, desc="한 다리 대퇴사두·둔근·균형 (실험적: 균형 제어 불안정)", stars=3, prebalance=True),
    Activity("oa_pushup", "한 팔 푸시업", "exercise", ("hand_r", "foot_r", "foot_l"), "parallettes",
             [OA_PUSH_TOP, OA_PUSH_BOT], 3.0, soft=("shoulder_elv", "elv_angle", "shoulder_rot", "wrist", "ankle", "hip", "hip_add", "knee", "spine", "spine_lat", "spine_rot"),
             desc="한쪽 가슴·삼두·코어", stars=4),
    Activity("muscleup", "머슬업", "exercise", ("hand_r", "hand_l"), "bar",
             [HANG, MU_PULL, MU_TRANS, MU_TOP], 4.5, desc="폭발적 당기기 + 밀기 전환", clearance=0.25, stars=4),
    Activity("oa_pullup", "한 팔 풀업", "exercise", ("hand_r",), "bar",
             [OA_HANG, OA_PULL_TOP], 3.6, desc="한쪽 광배근·이두·악력", clearance=0.25, stars=5),
    # ---- 기술 (버티기 챌린지) ----
    Activity("lsit", "L-싯", "skill", ("hand_r", "hand_l"), "parallettes", [LSIT], hold=8, tol_deg=20,
             desc="고관절 굴곡근·복근·삼두", clearance=0.08, stars=2),
    Activity("tuck_planche", "턱 플란체", "skill", ("hand_r", "hand_l"), "parallettes", [PLANCHE_TUCK], hold=6,
             desc="전면 삼각근·전완·코어", clearance=0.08, stars=3, reflex=True, prebalance=True),
    Activity("tuck_fl", "턱 프론트 레버", "skill", ("hand_r", "hand_l"), "bar", [FRONT_LEVER_TUCK], hold=6,
             desc="광배근·후면 삼각근·복근", clearance=0.3, stars=3, prebalance=True),
    Activity("handstand", "물구나무 서기", "skill", ("hand_r", "hand_l"), "parallettes", [HANDSTAND], hold=10,
             desc="삼각근·승모·균형 (실험적: 균형 제어 불안정)", clearance=0.05, stars=3, prebalance=True),
    Activity("front_lever", "프론트 레버", "skill", ("hand_r", "hand_l"), "bar", [FRONT_LEVER], hold=5,
             desc="광배근·코어 전체", clearance=0.3, stars=4, unlock="tuck_fl", prebalance=True),
    Activity("back_lever", "백 레버", "skill", ("hand_r", "hand_l"), "bar", [BACK_LEVER], hold=5,
             desc="이두·가슴·후면 사슬", clearance=0.3, stars=4, unlock="tuck_fl", prebalance=True),
    Activity("planche", "풀 플란체", "skill", ("hand_r", "hand_l"), "parallettes", [PLANCHE], hold=4,
             desc="극한의 전면 삼각근", clearance=0.08, stars=5, unlock="tuck_planche", reflex=True, prebalance=True),
    Activity("human_flag", "휴먼 플래그", "skill", ("hand_r", "hand_l"), "pole", [HUMAN_FLAG], hold=4,
             desc="광배근·복사근·삼각근 (실험적)", clearance=0.3, stars=5, prebalance=True),
    Activity("iron_cross", "아이언 크로스", "skill", ("hand_r", "hand_l"), "rings", [IRON_CROSS], hold=3,
             desc="체조 링 끝판왕: 광배근·가슴·이두", clearance=0.3, stars=5, unlock="back_lever"),
    # ---- 기구 운동 (기구 탭에서 무게·세트·휴식 설정, 속도 기반 1RM 추정) ----
    Activity("back_squat", "바벨 백스쿼트", "exercise", ("foot_r", "foot_l"), "floor", [BSQ_TOP, BSQ_BOT], 3.4,
             soft=("elv_angle", "shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="바벨을 승모근 위에: 대퇴사두·둔근·척추기립근", stars=2, equip="back", mvt=0.30),
    Activity("front_squat", "바벨 프론트 스쿼트", "exercise", ("foot_r", "foot_l"), "floor", [FSQ_TOP, FSQ_BOT], 3.4,
             soft=("elv_angle", "shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="바를 어깨 앞에: 대퇴사두 위주, 상체가 곧아 허리 부담↓",
             stars=2, equip="front", mvt=0.30),
    Activity("deadlift", "바벨 데드리프트", "exercise", ("foot_r", "foot_l"), "floor", [DL_BOT, DL_TOP], 3.4,
             soft=("elv_angle", "shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="둔근·햄스트링·척추기립근·악력 (손에 쥔 무게 → 악력 한계)", stars=2, equip="hands", mvt=0.15),
    Activity("deadlift_floor", "바벨 데드리프트 (바닥에서)", "exercise", ("foot_r", "foot_l"), "floor", [DLF_BOT, DL_TOP], 4.6,
             soft=("elv_angle", "shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="바닥(원판 22.5 cm)에서 시작하는 정식 데드리프트: 둔근·햄스트링·척추기립근·대퇴사두",
             stars=2, equip="hands", mvt=0.15, ease="quintic"),
    Activity("ohp", "바벨 오버헤드 프레스", "exercise", ("foot_r", "foot_l"), "floor", [OHP_BOT, *OHP_MID, OHP_TOP], 3.0,
             soft=("elv_angle", "shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="삼각근·삼두·코어", stars=2, equip="hands", mvt=0.19),
    Activity("bb_row", "바벨 로우", "exercise", ("foot_r", "foot_l"), "floor", [ROW_BOT, ROW_TOP], 2.8,
             soft=("elv_angle", "shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="광배근·후면 삼각근·이두·척추기립근", stars=2, equip="hands", mvt=0.40),
    Activity("bench_press", "바벨 벤치프레스", "exercise", ("back", "seat"), "bench", [BENCH_TOP, *BENCH_MID, BENCH_BOT], 3.0,
             soft=("shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="대흉근·전면 삼각근·삼두 (벤치에 누워 바를 가슴까지, 발은 바닥 접촉)", stars=2, equip="hands", mvt=0.17, clearance=0.0),
    Activity("cable_pushdown", "케이블 푸시다운", "exercise", ("foot_r", "foot_l"), "floor", [PD_TOP, PD_BOT], 2.8,
             # 어깨 회전은 순응 목록에서 뺌: 순응(kp 40)이면 위팔 회전이 90° 넘게 흘러 20 kg 에서 무너짐 (정적 필요는 어깨 신전 근력의 30 %)
             soft=("wrist", "wrist_dev", "pro_sup"), desc="삼두 (높은 도르래, 위팔 고정)", stars=1, equip="cable",
             mvt=0.25, cable=(0.0, -0.12, 0.90)),
    Activity("lat_pulldown", "랫 풀다운", "exercise", ("seat",), "seat", [LP_TOP, LP_BOT], 3.2,
             soft=("shoulder_rot", "wrist", "wrist_dev", "pro_sup", "ankle"), desc="광배근·이두 (앉아서 머리 위 도르래)", stars=1,
             equip="cable", mvt=0.30, cable=(0.0, -0.05, 0.55), clearance=0.0),
    Activity("seated_row", "시티드 케이블 로우", "exercise", ("seat", "foot_r", "foot_l"), "seat", [SROW_FWD, SROW_BACK], 3.0,
             soft=("shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="광배근·능형근·후면 삼각근·이두 (앉아서 낮은 도르래를 배 쪽으로)",
             stars=1, equip="cable", mvt=0.35, cable=(0.0, -0.60, -0.20)),
    Activity("bike", "자전거 에르고미터", "exercise", ("seat", "hand_r", "hand_l"), "bike", [BIKE], 60.0 / 70,
             soft=("shoulder_rot", "wrist", "wrist_dev", "pro_sup", "elv_angle", "shoulder_elv", "elbow"),   # 핸들 잡은 팔은 순응 (목표 자세와 싸우지 않게)
             desc="대퇴사두·둔근·종아리 (케이던스·파워 설정, 1 회전 = 1 회)",
             stars=1, clearance=0.15, target_reps=60),   # 크랭크 아래쪽에서 발이 바닥에 닿지 않게
    Activity("db_curl", "덤벨 컬", "exercise", ("foot_r", "foot_l"), "floor", [CURL_BOT, CURL_TOP], 3.6,
             soft=("elv_angle", "shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="이두·상완근", stars=1, equip="db", mvt=0.20),
    Activity("goblet_squat", "케틀벨 고블릿 스쿼트", "exercise", ("foot_r", "foot_l"), "floor", [GOBLET_TOP, GOBLET_BOT], 3.2,
             soft=("elv_angle", "shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="가슴 앞에 케틀벨: 대퇴사두·코어", stars=1, equip="hands", mvt=0.30),
    Activity("farmer_hold", "파머스 홀드 (덤벨 들고 버티기)", "skill", ("foot_r", "foot_l"), "floor", [FARMER], hold=30,
             soft=("elv_angle", "shoulder_rot", "wrist", "wrist_dev", "pro_sup"), desc="악력·승모근 지구력", stars=2, equip="db"),
    # ---- 자유 ----
    Activity("stand", "서 있기 (휴식 자세)", "exercise", ("foot_r", "foot_l"), "floor", [STAND], 3.0, desc="기본 자세"),
    Activity("march", "제자리 걷기", "exercise", ("foot_r", "foot_l"), "floor", [STAND], 3.0,
             desc="발 내딛기 반응으로 번갈아 들었다 디딤 (실험적)", target_reps=20),
    Activity("walk", "걷기", "exercise", ("foot_r", "foot_l"), "floor", [STAND], 3.0,
             desc="한 걸음 25 cm, 체중 이동 → 스윙 → 착지 반복 (실험적)", target_reps=20),
    Activity("freefall", "지지 없음 (자유 낙하 테스트)", "exercise", (), "none", [STAND], 3.0, desc="디버그용", clearance=0.4),
]
ACT_BY_KEY = {a.key: a for a in ACTIVITIES}
