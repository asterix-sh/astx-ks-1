#!/bin/sh
# Gets the Freesound Loop Dataset's loops ready for the key network: unpacks the ones training/key_dataset.py
# lists (those with one agreed key), repeats each to thirty seconds, as a loop is heard in a song, and makes
# their features.
# Usage: training/prepare_loops.sh FOLDER DSP [JOBS]
#   FOLDER  the datasets folder, holding fsl10k/FSL10K.zip and fsl10k/ann (annotations.zip unpacked)
#   DSP     the astx_ks program (this repository's CMakeLists.txt)
# Needs ffmpeg. Writes FOLDER/fsl10k/looped/<id>.wav and FOLDER/features/loops/<id>.f32.
set -eu

folder="$1"
dsp="$2"
jobs="${3:-8}"
here="$(cd "$(dirname "$0")" && pwd)"

cd "$folder/fsl10k"
python3 -c "
import pathlib, sys
sys.path.insert(0, '$here')
import key_dataset
print('\n'.join(pathlib.Path(file).stem for file, _, _ in key_dataset.loops(pathlib.Path('$folder'))))" > wanted.txt

sed 's|.*|audio/wav/&_*|' wanted.txt | xargs unzip -q -o FSL10K.zip
mkdir -p looped

while read -r id; do
    for wav in audio/wav/"$id"_*; do
        echo "$wav looped/$id.wav"
    done
done < wanted.txt | xargs -P "$jobs" -n 2 sh -c 'ffmpeg -v error -y -stream_loop -1 -i "$0" -t 30 -ac 1 "$1" < /dev/null'

ls looped/*.wav | xargs -P "$jobs" -n 40 "$dsp" --key-features "$folder/features/loops"
echo "$(ls "$folder/features/loops" | wc -l) loops ready"
