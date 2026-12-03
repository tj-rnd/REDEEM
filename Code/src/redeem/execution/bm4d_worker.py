"""Isolated local BM4D CLI worker. No GUI, network, model or calibration access."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..contracts import ImageVolume
from ..denoising.bm4d import denoise_bm4d
from .tyger import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory
    settings = json.loads((directory/'request.json').read_text(encoding='utf-8'))
    image = ImageVolume(data=np.load(directory/'input.npy', allow_pickle=False), units=settings['units'])
    def progress(message):
        write_json(directory/'progress.json', {'message': message})
    result = denoise_bm4d(image, sigma_real=settings['sigma_real'], sigma_imag=settings['sigma_imag'],
                         threads=settings['threads'], progress=progress)
    progress('BM4D · saving worker output')
    np.save(directory/'output.npy', result.denoising_pair.output_image.data, allow_pickle=False)
    write_json(directory/'result.json', dict(result.provenance['denoising']))


if __name__ == '__main__':
    main()
