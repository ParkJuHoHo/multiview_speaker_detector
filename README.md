# AI Speaker Detection Switching Assistant

비디오 스위처의 멀티뷰(Multiview) 화면에서 오디오 신호 없이 **입술 움직임(시각 정보)**만으로 발화자를 실시간 추적·표시하는 독립형(Standalone) 스위칭 보조 프로그램입니다.

## 주요 기능
- **4분할 관심 영역(ROI) 경량 처리:** OpenCV로 멀티뷰 화면 내 카메라 영역만 개별 크롭해 연산 부하를 줄이고, 결과를 원본 프레임 좌표에 복원해 표시합니다.
- **실시간 발화자 감지:** MediaPipe Face Landmarker로 상·하 입술 랜드마크의 유클리디안 거리 변화량(Delta)을 계산해 발화 여부를 판별합니다.
- **발화 유지 및 깜빡임 억제:** 짧은 호흡 사이 끊김을 방지하는 `Speaking Hold`와 일시적 검출 유실 시 직전 좌표를 유지하는 `Box Hold` 기능을 지원합니다.
- **실시간 단축키 튜닝 & 설정 저장:** 촬영 환경에 맞춰 임계값과 유지 프레임을 즉시 조절하고 `config.json`에 저장할 수 있습니다.


## 파일 구성
- `blackmagic.py`: Blackmagic ATEM Mini 멀티뷰 환경용 발화자 인식 프로그램
- `feelworld.py`: Feelworld 스위처 멀티뷰 환경용 발화자 인식 프로그램
- `point mapping.py`: 멀티뷰 화면 내 4분할 관심 영역(ROI) 좌표 매핑 보조 스크립트
- `face_landmarker.task`: MediaPipe 얼굴/입술 랜드마크 모델 파일 (실행 파일과 같은 폴더에 위치)
- `config.json`: ROI 좌표 및 임계값·유지 프레임 설정 저장 파일

## 하드웨어 연결 및 캡처보드 인식
- **표준 스위처:** 멀티뷰 전용 출력(HDMI/SDI) → USB HDMI 캡처보드 → 분석용 PC
- **소형 스위처(ATEM Mini) 우회 구성:** `USB-C`(PGM 출력) → OBS Studio 송출, 단일 `HDMI`(Multiview 설정) → USB HDMI 캡처보드 → 분석용 PC
- **캡처보드 인식 확인:** 프로그램 실행 전 PC에서 USB 캡처보드가 웹캠(영상 입력 장치)으로 정상 인식되는지 확인하세요. 내장 웹캠이나 다른 가상 카메라가 연결된 경우, 소스 코드 내 `cv2.VideoCapture(인덱스)` 번호(예: `0`, `1`, `2`)를 캡처보드 장치 번호에 맞게 수정하면 됩니다.
## 단축키 안내
| 단축키 | 기능 |
| :---: | :--- |
| `W` / `S` | 발화 판별 임계값(Threshold) 증감 |
| `Z` / `X` | 발화 유지 프레임(Speaking Hold) 증감 |
| `A` / `D` | 박스 유지 프레임(Box Hold) 증감 |
| `K` | 현재 설정값 `config.json` 저장 |

## 요구 환경 및 설치
- **하드웨어:** 멀티뷰 출력이 가능한 비디오 스위처, USB HDMI 캡처보드, 일반 데스크톱/노트북
- **주요 라이브러리:** `opencv-python`, `mediapipe`
