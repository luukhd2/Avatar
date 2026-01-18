"""
"""
import pathlib
import pandas as pd
import logging

from word_analysis import _get_lemma_frequencies_for_texts, _load_spacy_model
from parser import load_srt_file


def _get_lemma_frequencies_for_str(str_path):
    """
    """
    subtitles = load_srt_file(str_path)
    # returns: <list> of tuples with format: 
    #      (<int> start time in milliseconds,
    #       <int> end time in milliseconds,
    #       <str> text)

    texts = [text for _, _, text in subtitles]
    nlp = _load_spacy_model()
    return _get_lemma_frequencies_for_texts(texts, nlp, include_stopwords=False)


def _test():
    script_dir = pathlib.Path(__file__).parent
    subtitle_p = script_dir.parent / "subtitles/whisper_out/Avatar - The Last Airbender_S01E01_The Boy in the Iceberg.srt"
    freqs = _get_lemma_frequencies_for_str(subtitle_p)
    for entry in freqs[:20]:
        print(entry)


def get_lemma_frequency_of_all():
    """
    """
    script_dir = pathlib.Path(__file__).parent
    out_dir = script_dir / "output"
    out_dir.mkdir(exist_ok=True)
    log_dir = script_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, filemode='w', filename=log_dir / "lemma_frequency.log",
                        format='%(asctime)s - %(levelname)s - %(message)s')
    
    # load all subtitle files
    subtitle_dir = script_dir.parent / "subtitles/whisper_out"
    logging.info(f"Processing subtitle files in directory: {subtitle_dir}")
    subtitle_files = list(subtitle_dir.glob("*.srt"))
    subtitle_files.sort(key=lambda p: p.name)
    logging.info(f"Found {len(subtitle_files)} subtitle files.")
    
    # list of lists of tuples with format: (<int> start, <int> end, <str> text)
    df = pd.DataFrame(columns=["subtitle_file", "sentence_i", "start_ms", "end_ms", "text"])
    for subtitle_file in subtitle_files:
        logging.info(f"Processing file: {subtitle_file.name}")
        subtitles = load_srt_file(subtitle_file)
        for i, (start_ms, end_ms, text) in enumerate(subtitles):
            df = pd.concat([df, pd.DataFrame({
                "subtitle_file": [subtitle_file.stem],
                "sentence_i": [i],
                "start_ms": [start_ms],
                "end_ms": [end_ms],
                "text": [text]
            })], ignore_index=True)
    output_csv = out_dir  / "subtitle_sentences.csv"
    df.to_csv(output_csv, index=False)
    logging.info(f"Saved subtitle sentences to {output_csv}")
    
    # get all texts
    texts = df["text"].tolist()
    assert pd.notnull(texts).all(), "Some texts are null!"
    nlp = _load_spacy_model()
    lemma_freqs = _get_lemma_frequencies_for_texts(texts, nlp, include_stopwords=False)
    # save lemma frequencies to CSV
    lemma_freqs_df = pd.DataFrame(lemma_freqs)
    output_lemma_csv = out_dir / "lemma_frequencies.csv"
    lemma_freqs_df.to_csv(output_lemma_csv, index=False)
    logging.info(f"Saved lemma frequencies to {output_lemma_csv}")

    # also save for those AFTER the intro. (50,000 ms)
    intro_cutoff_ms = 50000
    texts_after_intro = df[df["start_ms"] >= intro_cutoff_ms]["text"].tolist()
    lemma_freqs_after_intro = _get_lemma_frequencies_for_texts(texts_after_intro, nlp, include_stopwords=False)
    lemma_freqs_after_intro_df = pd.DataFrame(lemma_freqs_after_intro)
    output_lemma_after_intro_csv = out_dir / "lemma_frequencies_after_intro.csv"
    lemma_freqs_after_intro_df.to_csv(output_lemma_after_intro_csv, index=False)
    logging.info(f"Saved lemma frequencies after intro to {output_lemma_after_intro_csv}")
    

if __name__ == "__main__":
    _test()
    get_lemma_frequency_of_all()