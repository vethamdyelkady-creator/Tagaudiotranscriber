import asyncio
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from groq import Groq
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()

CHUNK_SECONDS = 180  # 3 دقائق لكل جزء
AUDIO_EXTENSIONS = {
    ".mp3", ".ogg", ".oga", ".m4a", ".wav", ".aac", ".flac", ".wma", ".opus", ".amr", ".mp4", ".webm"
}


def get_groq_client() -> Groq:
    return Groq(api_key=GROQ_API_KEY)


def split_audio_with_ffmpeg(input_path: Path, chunks_dir: Path) -> list[Path]:
    """يقطع الملف الصوتي إلى أجزاء متساوية بصيغة MP3 مناسبة للتفريغ."""
    output_pattern = str(chunks_dir / "chunk_%03d.mp3")
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-vn",
        "-ac", "1",          # قناة واحدة (Mono) لتقليل الحجم وتسريع التفريغ
        "-ar", "16000",      # 16kHz مثالي لموديلات Whisper
        "-b:a", "64k",       # معدل بت ثابت وصغير
        "-f", "segment",
        "-segment_time", str(CHUNK_SECONDS),
        "-reset_timestamps", "1",
        output_pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {proc.stderr[-500:]}")

    chunks = sorted(chunks_dir.glob("chunk_*.mp3"))
    if not chunks:
        raise RuntimeError("لم يتم إنتاج أي أجزاء صوتية من الملف.")
    return chunks


def transcribe_chunk_sync(client: Groq, chunk_path: Path, language: str | None = None) -> str:
    """يفرغ جزء صوتي واحد باستخدام Groq Whisper."""
    with open(chunk_path, "rb") as audio_file:
        kwargs = {
            "file": (chunk_path.name, audio_file.read()),
            "model": "whisper-large-v3-turbo",
            "response_format": "text",
            "temperature": 0.0,
        }
        if language:
            kwargs["language"] = language
        result = client.audio.transcriptions.create(**kwargs)

    if isinstance(result, str):
        return result.strip()
    return getattr(result, "text", str(result)).strip()


def extract_audio_telegram_file(update: Update):
    """يرجع (tg_file_obj, suggested_filename) إذا كانت الرسالة تحتوي على صوت."""
    msg = update.effective_message
    if not msg:
        return None, None

    if msg.voice:
        return msg.voice, f"voice_{msg.voice.file_unique_id}.ogg"

    if msg.audio:
        ext = Path(msg.audio.file_name).suffix.lower() if msg.audio.file_name else ".mp3"
        ext = ext if ext in AUDIO_EXTENSIONS else ".mp3"
        return msg.audio, f"audio_{msg.audio.file_unique_id}{ext}"

    if msg.document:
        mime = (msg.document.mime_type or "").lower()
        name = msg.document.file_name or ""
        ext = Path(name).suffix.lower()
        if mime.startswith("audio/") or ext in AUDIO_EXTENSIONS:
            safe_ext = ext if ext in AUDIO_EXTENSIONS else ".mp3"
            return msg.document, f"doc_{msg.document.file_unique_id}{safe_ext}"

    return None, None


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (
        "أهلاً بك! 👋\n\n"
        "اعمل **Forward (إعادة توجيه)** لأي ريكورد أو ملف صوتي أو `Document` صوتي من أي جروب مباشرة هنا — "
        "من غير ما تحمله على موبايلك.\n\n"
        "البوت هيقطعه أوتوماتيكياً، يفرغه بالكامل، ويرجع لك النص جاهز.\n\n"
        "أوامر اختيارية لتثبيت لغة معينة (افتراضياً يكتشف اللغة تلقائياً):\n"
        "• `/lang ar` — لتثبيت العربية\n"
        "• `/lang en` — لتثبيت الإنجليزية\n"
        "• `/lang auto` — للاكتشاف التلقائي"
    )
    await update.effective_message.reply_text(text, parse_mode="Markdown")


async def lang_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    args = context.args
    if not args:
        current = context.user_data.get("lang") or "auto"
        await update.effective_message.reply_text(
            f"اللغة الحالية: `{current}`\nاستخدم: `/lang ar` أو `/lang en` أو `/lang auto`",
            parse_mode="Markdown",
        )
        return

    choice = args[0].lower().strip()
    if choice in {"auto", "default", "none"}:
        context.user_data["lang"] = None
        await update.effective_message.reply_text("تم ضبط اللغة على: **اكتشاف تلقائي**.", parse_mode="Markdown")
    elif choice in {"ar", "arabic"}:
        context.user_data["lang"] = "ar"
        await update.effective_message.reply_text("تم تثبيت اللغة على: **العربية (`ar`)**.", parse_mode="Markdown")
    elif choice in {"en", "english"}:
        context.user_data["lang"] = "en"
        await update.effective_message.reply_text("تم تثبيت اللغة على: **الإنجليزية (`en`)**.", parse_mode="Markdown")
    else:
        await update.effective_message.reply_text("اختيار غير معروف. استخدم: `/lang ar` أو `/lang en` أو `/lang auto`", parse_mode="Markdown")


async def handle_audio_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    tg_obj, filename = extract_audio_telegram_file(update)
    if not tg_obj or not filename:
        return

    if not TELEGRAM_BOT_TOKEN or not GROQ_API_KEY:
        await msg.reply_text("خطأ في إعدادات السيرفر: تأكد من إضافة TELEGRAM_BOT_TOKEN و GROQ_API_KEY.")
        return

    status_msg = await msg.reply_text("⏳ جاري استلام الملف الصوتي...")
    temp_dir = Path(tempfile.mkdtemp(prefix="tg_transcribe_"))
    lang = context.user_data.get("lang")

    try:
        input_path = temp_dir / filename
        tg_file = await tg_obj.get_file()
        await tg_file.download_to_drive(custom_path=str(input_path))

        await status_msg.edit_text("✂️ جاري تقطيع الصوت تلقائياً لأجزاء صغيرة...")
        chunks_dir = temp_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        chunks = await asyncio.to_thread(split_audio_with_ffmpeg, input_path, chunks_dir)

        total = len(chunks)
        groq_client = get_groq_client()
        transcript_parts: list[str] = []

        for idx, chunk_path in enumerate(chunks, start=1):
            await status_msg.edit_text(f"🎙️ جاري تفريغ الجزء {idx} من {total}...")
            part_text = await asyncio.to_thread(transcribe_chunk_sync, groq_client, chunk_path, lang)
            if part_text:
                transcript_parts.append(part_text)

        full_text = "\n\n".join(transcript_parts).strip()
        if not full_text:
            await status_msg.edit_text("⚠️ لم يتم التقاط كلام واضح في الملف الصوتي.")
            return

        await status_msg.delete()

        # إرسال النص في رسائل بطول آمن (حد تليجرام 4096 حرف)
        max_len = 3900
        for i in range(0, len(full_text), max_len):
            chunk_str = full_text[i : i + max_len]
            prefix = f"📝 **التفريغ الصوتي ({(i // max_len) + 1}):**\n\n" if i == 0 else ""
            await msg.reply_text(prefix + chunk_str, parse_mode="Markdown" if i == 0 else None)

        # إرسال ملف TXT مرفق لتسهيل النسخ أو الحفظ لو النص طويل
        if len(full_text) > 1200:
            txt_path = temp_dir / "transcript.txt"
            txt_path.write_text(full_text, encoding="utf-8")
            with open(txt_path, "rb") as f:
                await msg.reply_document(document=f, filename="transcript.txt", caption="📄 نسخة نصية كاملة (.txt)")

    except Exception as e:
        logger.exception("Error processing audio")
        await status_msg.edit_text(f"❌ حصل خطأ أثناء المعالجة:\n`{str(e)[:400]}`", parse_mode="Markdown")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main() -> None:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN environment variable.")
    if not GROQ_API_KEY:
        raise RuntimeError("Missing GROQ_API_KEY environment variable.")

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("lang", lang_command))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO | filters.Document.ALL, handle_audio_message))

    logger.info("Bot is running...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
