import whisper
import re
import difflib
import os
from datetime import timedelta

def __format_timestamp(seconds):
    td = timedelta(seconds=max(0, seconds))
    total_seconds = int(td.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    ms = int(td.microseconds / 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"

def __normalize(text):
    return re.sub(r"[^a-zA-Z0-9']", "", text.lower())

def generate_srt(audio_path : str, lyrics_path : str, output_path="output.srt", model_size="large-v3-turbo"):
    """
    aligns lyrics with an audio and generates an SRT to use
    """

    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"audio file not found: {audio_path}")
    if not os.path.exists(lyrics_path):
        raise FileNotFoundError(f"lyrics file not found: {lyrics_path}")

    print(f"loading model '{model_size}' and transcribing lyrics...")
    model = whisper.load_model(model_size)
    result = model.transcribe(audio_path, word_timestamps=True)

    transcript = [
        {"text": w["word"], "norm": __normalize(w["word"]), "start": w["start"], "end": w["end"]}
        for s in result["segments"] for w in s["words"]
    ]

    with open(lyrics_path, "r", encoding="utf-8") as f:
        lyrics = [{"text": w, "norm": __normalize(w), "start": 0.0, "end": 0.0, "matched": False} 
                  for w in f.read().split()]

    matcher = difflib.SequenceMatcher(None, [l["norm"] for l in lyrics], [t["norm"] for t in transcript])
    
    for opcode, i1, i2, j1, _ in matcher.get_opcodes():
        if opcode == "equal":
            for k in range(i2 - i1):
                lyrics[i1 + k].update({
                    "start": transcript[j1 + k]["start"],
                    "end": transcript[j1 + k]["end"],
                    "matched": True
                })

    anchors = [(-1, 0.0)] + [(i, w["end"]) for i, w in enumerate(lyrics) if w["matched"]]
    
    if not lyrics[-1]["matched"]:
        last_timestamp = result["segments"][-1]["end"] if result["segments"] else 0.0
        anchors.append((len(lyrics), last_timestamp))

    for k in range(len(anchors) - 1):
        prev_index, prev_end = anchors[k]
        next_index, next_end = anchors[k+1]
        
        if next_index < len(lyrics) and lyrics[next_index]["matched"]:
            target_end = lyrics[next_index ]["start"]
        else:
            target_end = next_end

        gap_count = next_index - prev_index - 1
        if gap_count > 0:
            duration = max(0, target_end - prev_end)
            step = duration / gap_count
            
            for j in range(gap_count):
                index = prev_index + 1 + j
                lyrics[index]["start"] = prev_end + (j * step)
                lyrics[index]["end"] = prev_end + ((j + 1) * step)

    print(f"writing {len(lyrics)} subtitles to {output_path}")

    with open(output_path, "w", encoding="utf-8") as f:
            for i, word in enumerate(lyrics):
                f.write(f"{i + 1}\n")
                f.write(f"{__format_timestamp(word['start'])} --> {__format_timestamp(word['end'])}\n")
                f.write(f"{word['text']}\n\n")
                
    return output_path