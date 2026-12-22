import sys
import click
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.config import settings
from src.indexing import index_pdf_file
from src.store import vector_store
from src.rag import run_rag_pipeline
from src.learning import generate_summary, generate_quiz, generate_flashcards, get_document_raw_text
from src.export import export_summary_to_markdown, export_quiz_to_markdown, export_flashcards_to_markdown


@click.group()
def cli():
    """🤖 RAG Learning Companion CLI - Công cụ dòng lệnh tự học thông minh."""
    pass


@cli.command()
@click.argument("pdf_path", type=click.Path(exists=True))
@click.option("--chunk-size", default=800, help="Độ dài phân đoạn ký tự.")
@click.option("--overlap", default=150, help="Độ chồng lấp phân đoạn.")
def index(pdf_path, chunk_size, overlap):
    """📂 Nạp tài liệu PDF vào hệ thống Vector Database (Qdrant)."""
    click.echo(f"Đang tiến hành nạp tài liệu: {pdf_path}...")
    path = Path(pdf_path)
    
    try:
        num_chunks = index_pdf_file(path, chunk_size=chunk_size, chunk_overlap=overlap)
        if num_chunks > 0:
            click.secho(f"🎉 Thành công! Đã nạp tài liệu '{path.name}' thành {num_chunks} phân đoạn vào Qdrant.", fg="green")
        else:
            click.secho(f"⚠️ Thất bại: Không trích xuất được văn bản từ tài liệu.", fg="yellow")
    except Exception as e:
        click.secho(f"❌ Lỗi trong quá trình index: {e}", fg="red")


@cli.command()
@click.argument("query_string")
@click.option("--file", "-f", default=None, help="Lọc tìm kiếm theo tên file tài liệu cụ thể.")
@click.option("--limit", "-l", default=3, help="Số lượng nguồn tham chiếu tối đa.")
def query(query_string, file, limit):
    """🔍 Hỏi đáp thông minh (RAG QA) dựa trên kho tài liệu đã nạp."""
    click.echo(f"Đang tìm kiếm và xử lý câu trả lời cho câu hỏi: '{query_string}'...")
    
    try:
        response = run_rag_pipeline(query_string, file_name=file, limit=limit)
        
        click.secho("\n🤖 CÂU TRẢ LỜI CỦA AI:", fg="cyan", bold=True)
        click.echo("-" * 40)
        click.echo(response.answer)
        click.echo("-" * 40)
        
        if response.sources:
            click.secho("\n📚 NGUỒN THAM CHIẾU:", fg="green", bold=True)
            for i, src in enumerate(response.sources):
                click.echo(f"[{i+1}] File: {src.source_file} | Trang: {src.page_number} | Score: {src.score:.3f}")
                click.echo(f"    Context: \"{src.text[:120].strip()}...\"")
        else:
            click.echo("\n⚠️ Không tìm thấy nguồn tham chiếu cụ thể nào.")
    except Exception as e:
        click.secho(f"❌ Lỗi thực thi truy vấn: {e}", fg="red")


@cli.command()
@click.argument("file_name")
@click.option("--output", "-o", default=None, help="Đường dẫn lưu file tóm tắt (.md).")
def summary(file_name, output):
    """📝 Tạo Báo Cáo Tóm Tắt Tổng Quan (Executive Summary) cho tài liệu."""
    click.echo(f"Đang sinh bản tóm tắt cho tài liệu '{file_name}'...")
    
    try:
        summary_text = generate_summary(file_name, detailed=True)
        click.secho("\n📝 BÁO CÁO TÓM TẮT:", fg="yellow", bold=True)
        click.echo(summary_text)
        
        if output:
            out_path = Path(output)
        else:
            out_path = settings.DATA_DIR / f"summary_{Path(file_name).stem}.md"
            
        export_summary_to_markdown(file_name, summary_text, out_path)
        click.secho(f"\n💾 Đã lưu bản tóm tắt vào: {out_path}", fg="green")
    except Exception as e:
        click.secho(f"❌ Lỗi sinh tóm tắt: {e}", fg="red")


@cli.command()
@click.argument("file_name")
@click.option("--num", "-n", default=5, help="Số lượng câu hỏi trắc nghiệm.")
@click.option("--output", "-o", default=None, help="Đường dẫn lưu file MCQ (.md).")
def quiz(file_name, num, output):
    """✏️ Tạo Đề Thi Trắc Nghiệm Tự Học kèm đáp án trích dẫn từ tài liệu."""
    click.echo(f"Đang trích xuất văn bản và soạn {num} câu hỏi trắc nghiệm cho '{file_name}'...")
    
    try:
        text = get_document_raw_text(file_name)
        if not text:
            click.secho("⚠️ Tài liệu không tồn tại hoặc chưa được index.", fg="yellow")
            return
            
        quiz_data = generate_quiz(text, num_questions=num)
        
        click.secho(f"\n🎉 Đã soạn thành công {len(quiz_data.questions)} câu hỏi trắc nghiệm!", fg="green")
        
        if output:
            out_path = Path(output)
        else:
            out_path = settings.DATA_DIR / f"quiz_{Path(file_name).stem}.md"
            
        export_quiz_to_markdown(file_name, quiz_data, out_path)
        click.secho(f"💾 Đã xuất đề trắc nghiệm thông minh ra file: {out_path}", fg="green")
    except Exception as e:
        click.secho(f"❌ Lỗi sinh Quiz: {e}", fg="red")


@cli.command()
@click.argument("file_name")
@click.option("--num", "-n", default=5, help="Số lượng thẻ nhớ flashcard.")
@click.option("--output", "-o", default=None, help="Đường dẫn lưu file flashcards (.md).")
def flashcards(file_name, num, output):
    """🗂️ Tạo Bộ Thẻ Nhớ Học Tập (Flashcards) để ôn tập kiến thức cốt lõi."""
    click.echo(f"Đang biên soạn {num} thẻ nhớ học tập cho tài liệu '{file_name}'...")
    
    try:
        text = get_document_raw_text(file_name)
        if not text:
            click.secho("⚠️ Tài liệu chưa được index hoặc không có văn bản.", fg="yellow")
            return
            
        fc_data = generate_flashcards(text, num_flashcards=num)
        click.secho(f"\n🎉 Biên soạn thành công {len(fc_data.flashcards)} thẻ nhớ!", fg="green")
        
        if output:
            out_path = Path(output)
        else:
            out_path = settings.DATA_DIR / f"flashcards_{Path(file_name).stem}.md"
            
        export_flashcards_to_markdown(file_name, fc_data, out_path)
        click.secho(f"💾 Bộ thẻ nhớ đã được xuất ra file: {out_path}", fg="green")
    except Exception as e:
        click.secho(f"❌ Lỗi sinh Flashcards: {e}", fg="red")


@cli.command("list")
def list_files():
    """📋 Liệt kê toàn bộ danh sách các tài liệu đã nạp trong cơ sở dữ liệu."""
    click.echo("Đang truy xuất danh sách tài liệu...")
    try:
        files = vector_store.list_indexed_files()
        if files:
            click.secho("\n📂 CÁC TÀI LIỆU ĐÃ INDEX:", fg="cyan", bold=True)
            for f in files:
                click.echo(f"- {f}")
        else:
            click.echo("📭 Cơ sở dữ liệu trống. Chưa có tài liệu nào được nạp.")
    except Exception as e:
        click.secho(f"❌ Lỗi truy xuất danh sách: {e}", fg="red")


if __name__ == "__main__":
    cli()
