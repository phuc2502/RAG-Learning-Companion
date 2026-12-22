# RAG Learning Companion

Hỏi đáp có dẫn nguồn, tóm tắt và tạo bài ôn tập từ tài liệu PDF. Bạn có thể dùng **Streamlit** để học trực tiếp, **CLI** để xử lý tài liệu bằng dòng lệnh hoặc **FastAPI** để tích hợp vào ứng dụng khác.

[Giới thiệu](#giới-thiệu) · [Tính năng](#tính-năng) · [Kiến trúc](#kiến-trúc) · [Cài đặt](#cài-đặt) · [Cấu hình](#cấu-hình-môi-trường) · [Chạy dự án](#chạy-dự-án) · [Đóng góp](#đóng-góp)

## Giới thiệu

Giả sử bạn đang đọc một giáo trình về học máy và muốn biết *“Vì sao mô hình bị quá khớp?”*. Sau khi bạn nạp PDF, hệ thống tìm các đoạn liên quan, đưa chúng vào ngữ cảnh cho mô hình ngôn ngữ và trả về câu trả lời kèm tên tệp, số trang và đoạn trích để bạn đối chiếu. Đây là cách dự án áp dụng **Retrieval-Augmented Generation (RAG)**.

Bạn cũng có thể chọn một tài liệu đã lập chỉ mục để tạo bản tóm tắt, làm bài trắc nghiệm hoặc ôn lại khái niệm bằng thẻ nhớ.

## Tính năng

| Tác vụ | Khả năng |
| --- | --- |
| Lập chỉ mục | Trích xuất văn bản theo trang, chia đoạn có phần chồng lấp và lưu vector cùng thông tin nguồn trong Qdrant. |
| Hỏi đáp | Mở rộng truy vấn, lọc theo tệp hoặc khoảng trang qua API và tùy chọn xếp hạng lại bằng FlashRank. |
| Tóm tắt | Tóm tắt từng nhóm đoạn rồi tổng hợp thành bản tóm tắt toàn tài liệu. |
| Ôn tập | Tạo câu hỏi bốn lựa chọn kèm giải thích, chấm điểm và lật thẻ nhớ trên Streamlit. |
| Xuất học liệu | Lưu bản tóm tắt, đề trắc nghiệm và thẻ nhớ dưới dạng Markdown qua CLI. |
| Đánh giá | So sánh cách chia đoạn và đo chất lượng trả lời khi bật hoặc tắt xếp hạng lại. |

## Kiến trúc

Ba giao diện gọi trực tiếp các mô-đun Python dùng chung. Bạn có thể chạy Streamlit hoặc CLI độc lập với máy chủ FastAPI.

```mermaid
flowchart LR
    PDF[PDF] --> Split["Trích xuất và chia đoạn"]
    Split --> Embed["Tạo vector"]
    Embed --> DB[(Qdrant)]
    Q[Câu hỏi] --> Search["Mở rộng và vector hóa truy vấn"]
    Search --> Retrieve["Tìm đoạn theo bộ lọc"]
    DB --> Retrieve
    Retrieve --> Rank{"Bật FlashRank?"}
    Rank -->|Có| Sort[Xếp hạng lại]
    Sort --> QA["LLM trả lời theo ngữ cảnh"]
    Rank -->|Không| QA
    QA --> Answer[Câu trả lời và nguồn]
    DB --> Learn["Đọc các đoạn theo tên tệp"]
    Learn --> Generate["LLM tạo học liệu"]
    Generate --> Output["Tóm tắt, trắc nghiệm, thẻ nhớ"]
```

**Dữ liệu và quyền riêng tư.** Chế độ Qdrant cục bộ lưu chỉ mục trên máy. Khi dùng Gemini hoặc OpenAI, ứng dụng có thể gửi câu hỏi và nội dung tài liệu đến nhà cung cấp để tạo vector và sinh văn bản. Chỉ nạp tài liệu bạn được phép xử lý theo cách này.

## Cài đặt

Cần Python **3.10 trở lên**, pip và kết nối mạng để tải thư viện, mô hình hoặc gọi API. Chạy các lệnh từ thư mục chứa `pyproject.toml`. Nếu đã có `.env`, bỏ qua lệnh sao chép để giữ cấu hình hiện tại.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS và Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Nếu dùng FastAPI, cài thêm gói xử lý biểu mẫu tải tệp. Gói này chưa có trong [requirements.txt](requirements.txt) và [pyproject.toml](pyproject.toml).

```bash
python -m pip install python-multipart
```

## Cấu hình môi trường

Mở `.env` và thay các giá trị mẫu. Để trống khóa của dịch vụ bạn không dùng. Ví dụ cấu hình OpenAI cho lần chạy đầu tiên với Qdrant cục bộ như sau.

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=thay_bang_khoa_cua_ban
GEMINI_API_KEY=
QDRANT_MODE=local
```

Để dùng Gemini, đặt `LLM_PROVIDER=gemini`, điền `GEMINI_API_KEY` và chọn `GEMINI_MODEL` mà tài khoản của bạn có quyền sử dụng. Khởi động lại ứng dụng sau khi đổi cấu hình.

### Tham chiếu biến môi trường

Các giá trị mặc định dưới đây lấy từ [src/config.py](src/config.py). Xem thêm [tệp cấu hình mẫu](.env.example).

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` | Nhà cung cấp chính, có thể đổi thành `openai`. |
| `GEMINI_API_KEY`, `OPENAI_API_KEY` | Trống | Khóa truy cập từng dịch vụ. Giữ khóa trong `.env` và không đưa vào Git. |
| `GEMINI_MODEL` | `gemini-1.5-flash` | Tên mô hình sinh văn bản Gemini trong mã nguồn. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Tên mô hình sinh văn bản OpenAI. |
| `QDRANT_MODE` | `local` | Dùng ổ đĩa cục bộ hoặc đặt `server` để kết nối máy chủ Qdrant. |
| `QDRANT_LOCAL_PATH` | `storage/qdrant` | Thư mục lưu chỉ mục cục bộ. |
| `QDRANT_HOST`, `QDRANT_PORT` | `localhost`, `6333` | Địa chỉ và cổng khi chạy ở chế độ máy chủ. |
| `QDRANT_API_KEY` | Trống | Khóa nếu máy chủ yêu cầu xác thực. |
| `QDRANT_COLLECTION_NAME` | `rag_documents` | Tên bộ sưu tập vector. |
| `RETRIEVAL_LIMIT` | `5` | Số đoạn nguồn khi lời gọi không chỉ định giới hạn. CLI mặc định dùng 3. |
| `ENABLE_RERANKING` | `true` | Đặt `false` để bỏ qua bước xếp hạng lại. |
| `RERANKING_MODEL` | `ms-marco-MiniLM-L-12-v2` | Mô hình FlashRank, có thể cần tải ở lần chạy đầu. |

> **Chạy thử không cần khóa.** Để trống cả hai khóa API, đặt `ENABLE_RERANKING=false` và dùng `QDRANT_COLLECTION_NAME=rag_demo`. Ứng dụng có thể dùng văn bản và vector mô phỏng. Kết quả này chỉ phù hợp để thử giao diện. Khi chuyển sang API thật hoặc đổi mô hình tạo vector, hãy dùng bộ sưu tập mới và nạp lại PDF.

## Chạy dự án

Chọn một trong ba cách dưới đây. Khi dùng Qdrant cục bộ, hãy dừng tiến trình đang giữ thư mục chỉ mục bằng `Ctrl+C` trước khi mở giao diện khác. Để nhiều tiến trình cùng truy cập dữ liệu, dùng `QDRANT_MODE=server` với máy chủ Qdrant đang chạy.

### Streamlit

```bash
python -m streamlit run src/interfaces/ui.py
```

1. Mở [localhost:8501](http://localhost:8501) và chọn PDF trong **Nạp Tài Liệu Mới**.
2. Đợi thông báo nạp thành công và kiểm tra số đoạn lớn hơn 0.
3. Nhập câu hỏi dựa trên nội dung PDF, chọn **Hỏi Trợ Lý AI** rồi đối chiếu các trang được dẫn.
4. Chọn tài liệu trong phần ôn tập để tạo tóm tắt, trắc nghiệm hoặc thẻ nhớ.

### CLI

Ví dụ dưới đây dùng tệp `giao-trinh.pdf` trong thư mục gốc. Lệnh `index` nhận đường dẫn. Các lệnh sau dùng tên tệp do `list` trả về.

```bash
python -m src.interfaces.cli index "giao-trinh.pdf" --chunk-size 800 --overlap 150
python -m src.interfaces.cli list
python -m src.interfaces.cli query "Vì sao mô hình bị quá khớp?" --file "giao-trinh.pdf" --limit 3
python -m src.interfaces.cli summary "giao-trinh.pdf" -o tom-tat.md
python -m src.interfaces.cli quiz "giao-trinh.pdf" -n 5 -o trac-nghiem.md
python -m src.interfaces.cli flashcards "giao-trinh.pdf" -n 10 -o the-nho.md
```

Bỏ `-o` để lưu học liệu vào `data/`. Dùng `python -m src.interfaces.cli --help` để xem danh sách lệnh.

### FastAPI

```bash
python -m uvicorn src.interfaces.api:app --reload
```

Mở [Swagger UI](http://127.0.0.1:8000/docs). Dùng `POST /index` để tải PDF, kiểm tra tên tệp bằng `GET /files`, sau đó thử `POST /query` với nội dung JSON sau.

```json
{
  "query": "Vì sao mô hình bị quá khớp?",
  "file_name": "giao-trinh.pdf",
  "page_start": 1,
  "page_end": 20,
  "limit": 3
}
```

Chỉ `query` là bắt buộc. Phản hồi chứa `answer` và danh sách `sources`. Mỗi nguồn gồm `source_file`, `page_number`, `text` và `score`.

| Phương thức | Đường dẫn | Đầu vào |
| --- | --- | --- |
| GET | `/` | Xem thông tin dịch vụ. |
| POST | `/index` | Biểu mẫu `multipart/form-data` với trường `file` chứa PDF. |
| GET | `/files` | Liệt kê tên tệp đã lập chỉ mục. |
| POST | `/query` | JSON theo ví dụ trên. |
| POST | `/generate-summary` | JSON gồm `file_name` và tùy chọn `detailed`. |
| POST | `/generate-quiz` | Tham số URL `file_name` và `num_questions` (mặc định 5). |
| POST | `/generate-flashcards` | Tham số URL `file_name` và `num_flashcards` (mặc định 5). |

### Đánh giá

```bash
python -m src.evaluation.run_chunking
python -m src.evaluation.run_reranking
```

Lệnh đầu so sánh các chiến lược chia đoạn. Trước khi chạy lệnh thứ hai, kiểm tra [bộ câu hỏi đánh giá](src/evaluation/benchmark_rag.csv) và nạp tài liệu phù hợp. Quá trình so sánh có và không có FlashRank dùng mô hình ngôn ngữ để chấm câu trả lời và có thể phát sinh chi phí API.

### Xử lý sự cố

| Hiện tượng | Cách kiểm tra |
| --- | --- |
| PDF không tạo được đoạn văn bản | Thử chọn và sao chép chữ trong PDF. Với bản quét chỉ chứa ảnh, hãy nhận dạng văn bản bằng OCR trước khi nạp. |
| Câu trả lời mang tính mô phỏng | Tìm `mock` trong nhật ký, kiểm tra khóa, quyền truy cập mô hình và lỗi gọi API. Nếu vector đã được mô phỏng, lập chỉ mục lại trong bộ sưu tập mới. |
| Thiếu nội dung khi tạo đề hoặc thẻ nhớ | Hàm `get_document_raw_text` hiện đọc tối đa 1.000 bản ghi trước khi lọc theo tệp. Thử nạp riêng tài liệu vào bộ sưu tập mới. |

## Cấu trúc thư mục

```text
.
├── src/
│   ├── interfaces/       # Streamlit, Click CLI, FastAPI và kiểu giao diện
│   ├── evaluation/       # Kịch bản đánh giá và benchmark_rag.csv
│   ├── prompts/          # Mẫu Jinja2 cho hỏi đáp và tạo học liệu
│   ├── config.py         # Cấu hình Pydantic Settings
│   ├── schemas.py        # Kiểu dữ liệu yêu cầu, phản hồi và học liệu
│   ├── indexing.py       # Đọc PDF và chia đoạn
│   ├── store.py          # Lưu và tìm kiếm vector trong Qdrant
│   ├── filters.py        # Bộ lọc tên tệp và số trang
│   ├── rag.py            # Truy xuất, xếp hạng lại và trả lời
│   ├── llm.py            # Gemini, OpenAI và chế độ mô phỏng
│   ├── learning.py       # Tạo tóm tắt, trắc nghiệm và thẻ nhớ
│   └── export.py         # Xuất Markdown
├── data/                 # PDF tải lên và học liệu xuất mặc định
├── storage/              # Chỉ mục cục bộ và bộ nhớ đệm FlashRank
├── .env.example
├── pyproject.toml
├── requirements.txt
└── README.md
```

Ứng dụng tự tạo `data/` và `storage/` khi khởi tạo cấu hình.

## Đóng góp

1. Mô tả lỗi kèm các bước tái hiện hoặc nêu tình huống sử dụng cho tính năng mới.
2. Tạo nhánh riêng, ví dụ `fix/pdf-page-filter`. Giữ mỗi thay đổi tập trung vào một vấn đề.
3. Kiểm tra bằng một PDF có thể chia sẻ. Xác nhận tệp xuất hiện trong `list`, truy vấn trả đúng nguồn và học liệu xuất được sang Markdown. Nếu sửa truy xuất, ghi lại kết quả đánh giá trước và sau.
4. Mở pull request kèm mô tả, lệnh đã chạy và kết quả. Cập nhật tài liệu nếu thay đổi cấu hình hoặc cách sử dụng. Loại bỏ khóa API, PDF riêng tư và dữ liệu chỉ mục khỏi bản gửi.

## Giấy phép

Dự án khai báo giấy phép **MIT** trong [pyproject.toml](pyproject.toml). Thư mục gốc hiện chưa có tệp `LICENSE` chứa toàn văn giấy phép và thông tin bản quyền.

## Lộ trình

Các đề xuất dưới đây chưa có lịch phát hành.

- [ ] Bổ sung kiểm thử tự động cho bộ lọc theo trang, trích dẫn và xuất Markdown.
- [ ] Phân trang khi đọc dữ liệu từ Qdrant để tạo học liệu cho bộ sưu tập lớn.
- [ ] Hiển thị cảnh báo trên giao diện khi hệ thống chuyển sang kết quả mô phỏng.
- [ ] Hỗ trợ OCR cho PDF dạng ảnh quét.
