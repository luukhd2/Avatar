
cd "/Users/kcd635/Downloads/avatar/Avatar - The Last Airbender BDRip 1080p/subtitles"
ls -d "/Users/kcd635/Downloads/avatar/Avatar - The Last Airbender BDRip 1080p"/*/* | grep ".mkv" > mkv_files.txt



# for each line in mkv_files.txt, run whisper command
while IFS= read -r line; do
    output_file="./whisper_out/$(basename "${line%.*}").srt"
    if [ -f "$output_file" ]; then
        echo "Output file $output_file already exists. Skipping..."
        continue
    else
        whisper "$line" --model medium --device cpu --output_dir ./whisper_out --output_format "srt" --task transcribe --language ru --condition_on_previous_text False --no_speech_threshold 0.3
        ## whisper-ctranslate2 "$line" --model medium --device mps --output_dir ./whisper_out --output_format "srt" --task transcribe --language ru --condition_on_previous_text False --no_speech_threshold 0.3
        ##insanely-fast-whisper "$line" --model medium --device cpu --output_dir ./whisper_out --output_format "srt" --task transcribe --language ru --condition_on_previous_text False --no_speech_threshold 0.3
    fi

done < mkv_files.txt


# run it for an mp4 file
MP4_PATH="~/Downloads/angery russian trim.mp4"
MP4_PATH="${MP4_PATH/#\~/$HOME}"
# check if exists
if [ ! -f "$MP4_PATH" ]; then
    echo "File $MP4_PATH does not exist. Exiting..."
    exit 1
fi
whisper "$MP4_PATH" --model large --device cpu --output_dir ./whisper_out --output_format "srt" --task transcribe --language ru 
