import logging
import os
def preprocessing():
    from src.transcriptions_pipeline.text_pipeline import main as text_pipeline_main
    from src.matcher_pipeline.match_video_length_and_transcription import main as match_video_transcription_main
    text_pipeline_main()
    match_video_transcription_main()

def hello():

    print("Hello from crocosign!")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, filename=f"./.logs/crocosign_{os.getpid()}.log", format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", encoding='utf-8', filemode='w')
    preprocessing()
    hello()

