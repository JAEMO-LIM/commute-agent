# 출퇴근 혼잡 회피 출발시각 추천 에이전트
**13조** · 인공지능 개론 기말 프로젝트

지하철이 덜 붐비는 시각에 출근·퇴근하고 싶은 사람에게, 혼잡도 데이터와 서울시 안내 문서를 근거로 도착 마감을 지키는 출발 시각을 추천합니다.

- 앱 주소: https://commute-agent-cnjtkier5nozbysdqns2no.streamlit.app
- SPEC.md(무엇을 만드는가), AGENTS.md(어떻게 만들고 검증하는가)
- AI가 생성한 답이며 틀릴 수 있습니다.

## 사용 방법
목표를 한 줄로 쓰고 「추천 받기」를 누릅니다. 도착 마감 시각과 소요 시간(분)은 꼭 적어 주세요.

- 평일 아침 강남역 2호선 내선, 7시 이후에 출발해서 9시까지 도착해야 하고 30분 걸려. 너무 붐비지 않게 추천해 줘.
- 평일 아침 신도림역 2호선 내선, 8시 30분까지 도착해야 하고 40분 걸려. 가장 한산한 시간으로 추천하고 결과를 저장해 줘.
- 평일 저녁 시청역 2호선 외선 퇴근길, 20시까지 집에 도착해야 하고 35분 걸려. 6시 전후로 비교해 줘.

## 키 설정
1. `.streamlit/secrets.toml.example` 을 `.streamlit/secrets.toml` 로 복사하고 GEMINI_API_KEY 를 입력
2. 배포 시 Streamlit Community Cloud 앱 설정 > Secrets 칸에 같은 내용을 붙여 넣기
3. 키가 GitHub에 올라갔다면 파일 삭제로는 부족하므로 발급처에서 키를 삭제하고 재발급

## 실행
pip install -r requirements.txt && streamlit run app.py && pytest

- 명령줄로만 돌려 보기: `python agent.py "목표 문장"`
- 저장 도구(save_plan)는 화면의 승인 단추를 눌러야 실행되며, 저장 위치는 `outputs/saved_plans.jsonl` (GitHub에는 올라가지 않음). 배포 서버의 파일은 재시작하면 사라진다.

## 데이터와 문서 출처
- 데이터: 서울교통공사 지하철혼잡도정보 (공공데이터포털 data.go.kr), `data/subway_congestion.csv` — 이용허락범위 제한 없음 ([공공데이터포털](https://www.data.go.kr/data/15071311/fileData.do))
- 문서(`docs/`, 서울특별시 누리집 · 서울시 뉴스룸 페이지를 PDF로 저장한 것. 본문은 고치지 않고 파일의 작성자 정보만 지움). 5개 모두 **공공누리 제4유형**(출처표시 · 상업적 이용금지 · 변경금지):

| 파일 | 내용 | 출처 |
|---|---|---|
| 서울시_혼잡도_단계기준_2023-10-27.pdf | 혼잡도 단계 기준(여유~혼잡2), 혼잡도 확인 방법 (2023-10-27) | https://news.seoul.go.kr/traffic/archives/508221 |
| 서울시_지하철_혼잡도_측정방식_설명자료_2023-04-19.pdf | 혼잡도 측정 방식 | https://mediahub.seoul.go.kr/archives/2007662 |
| 서울시_탑승전_혼잡도확인_2024-08-08.pdf | 칸별 혼잡도 안내, 앱 이용 | https://news.seoul.go.kr/traffic/archives/512733 |
| 서울시_대중교통_혼잡_완화_해법_2024-04-02.pdf | 증편 · 예비차 등 혼잡 완화 대책 (시민기자 칼럼) | https://mediahub.seoul.go.kr/archives/2010746 |
| 서울시_봄철_지하철_혼잡안전관리_2024-05-03.pdf | 출퇴근 혼잡 시간대, 예비열차 투입 | https://news.seoul.go.kr/traffic/archives/512200 |

- 한계: 시차출근제를 다룬 공식 문서는 넣지 못했다. 이 주제는 「확인할 수 없음」으로 답한다.
