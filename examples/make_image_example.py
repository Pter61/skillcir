"""Create original synthetic image fixtures for optional OpenCLIP integration.

Three simple geometric drawings for trying the image pipeline end to end.
Requires Pillow. Refuses to overwrite an existing directory.
"""
from pathlib import Path
import argparse
import json
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    specs = [('red_circle', 'circle', '#c93535'),
             ('blue_circle', 'circle', '#286eb5'),
             ('blue_square', 'square', '#286eb5')]
    for name, shape, color in specs:
        image = Image.new('RGB', (256, 256), 'white')
        draw = ImageDraw.Draw(image)
        bounds = (45, 45, 211, 211)
        if shape == 'circle':
            draw.ellipse(bounds, fill=color)
        else:
            draw.rectangle(bounds, fill=color)
        image.save(args.output / f'{name}.png')
        image.close()
    manifest = {'format': 'skillcir.images.v1',
                'gallery': [{'id': name, 'path': f'{name}.png'} for name, _, _ in specs],
                'queries': [{'id': 'change_circle_color',
                             'reference_image': 'red_circle.png',
                             'target_description': 'a blue circle on a white background',
                             'instruction': 'change the red circle to blue',
                             'removal_phrase': 'red color',
                             'active_skills': ['TextSkill', 'InstSkill', 'RefSkill', 'EntityNeg'],
                             'relevant_ids': ['blue_circle']}]}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(args.output / 'manifest.json')


if __name__ == '__main__':
    main()
