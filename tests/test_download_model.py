import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


SOURCE = (Path(__file__).resolve().parents[1] / 'download_model.sh').read_text()
PAYLOAD = b'GGUF test weights\n'
PREVIOUS = b'GGUF previous weights\n'
FILES = dict(re.findall(r'^(\w+_FILE)="([^"]+)"$', SOURCE, re.M))
TARGETS = {
    'q36-q2': ['Q2_FILE'],
    'q36-q4': ['Q4_FILE'],
    'q38-27b': ['DENSE_FILE'],
    'q38-27b-q6': ['DENSE_Q6_FILE'],
    'qwen4-35b': ['QWEN4_FILE', 'QWEN4_ENGRAM_FILE'],
    'qwen4-35b-q4': ['QWEN4_Q4_FILE', 'QWEN4_ENGRAM_FILE'],
    'qwen4-vision': ['QWEN4_VISION_FILE'],
    'q38-fn': ['FLASH_FILE', 'FLASH_NGRAM_FILE'],
    'glimmer15': ['MUSE_FILE'],
    'muse-vision': ['MUSE_VISION_FILE'],
    'muse-dflash2': ['MUSE_DFLASH2_FILE'],
    'inkling2-mini': ['INKLING_FILE'],
    'inkling2-mini-dspark': ['INKLING_DSPARK_FILE'],
    'inkling2-mini-vision': ['INKLING_VISION_FILE'],
    'nemochonk': ['NEMOCHONK_FILE'],
    'nemochonk-mtp': ['NEMOCHONK_MTP_FILE'],
    'nemochonk-vision': ['NEMOCHONK_VISION_FILE'],
    'qwen36-vision': ['VISION_FILE'],
    'qwen38-vision': ['DENSE_VISION_FILE'],
}


class DownloadModel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='q36 download ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        for name in ('cat', 'mkdir', 'mv', 'ln', 'dirname', 'wc'):
            (self.bin / name).symlink_to(shutil.which(name))
        hash_tool = next((name for name in ('sha256sum', 'shasum') if shutil.which(name)), None)
        if hash_tool is None:
            self.skipTest('requires sha256sum or shasum')
        (self.bin / hash_tool).symlink_to(shutil.which(hash_tool))
        self.script = self.root / 'download_model.sh'
        # Exercise real hashing and file operations without multi-GB fixtures.
        source = re.sub(r'expected_bytes=\d+', f'expected_bytes={len(PAYLOAD)}', SOURCE)
        source = re.sub(r'expected_sha=[0-9a-f]{64}',
                        f'expected_sha={hashlib.sha256(PAYLOAD).hexdigest()}', source)
        source = re.sub(r'previous_bytes=\d+', f'previous_bytes={len(PREVIOUS)}', source)
        source = re.sub(r'previous_sha=[0-9a-f]{64}',
                        f'previous_sha={hashlib.sha256(PREVIOUS).hexdigest()}', source)
        self.script.write_text(source)
        curl = self.bin / 'curl'
        curl.write_text(f'#!{sys.executable}\n' + '''import os
from pathlib import Path
import sys
args = sys.argv[1:]
assert args[args.index('-C') + 1] == '-'
out = Path(args[args.index('-o') + 1])
with open(os.environ['CURL_LOG'], 'a') as log:
    log.write(args[-1] + '\\n')
payload = b'GGUF test weights\\n'
mode = os.environ.get('CURL_MODE')
if mode == 'interrupt':
    out.write_bytes(payload[:5])
    sys.exit(18)
if mode == 'short':
    payload = payload[:-1]
if mode == 'corrupt':
    payload = b'X' + payload[1:]
offset = out.stat().st_size if out.exists() else 0
with out.open('ab') as dst:
    dst.write(payload[offset:])
''')
        curl.chmod(0o755)
        self.out = self.root / 'weights'
        self.out.mkdir()
        self.log = self.root / 'curl.log'
        self.env = dict(os.environ, PATH=str(self.bin), HOME=str(self.root),
                        HF_TOKEN='', Q36_GGUF_DIR='weights', CURL_LOG=str(self.log))
        self.env.pop('CURL_MODE', None)
        self.link = self.root / 'q36moe.gguf'

    def run_model(self, target='q36-q2', *options):
        return subprocess.run(['/bin/sh', str(self.script), target, *options],
                              env=self.env, capture_output=True, text=True)

    def assert_rejected(self, result, message):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(message, result.stderr)
        self.assertFalse(self.link.is_symlink())

    def test_usage(self):
        result = self.run_model('--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        usage = result.stdout.split('Usage:\n')[1].split('\n\n')[0]
        self.assertEqual(usage.splitlines(),
                         [f'  ./download_model.sh {target} [--token TOKEN]' for target in TARGETS])
        descriptions = result.stdout.split('Targets:\n')[1].split('Options:')[0]
        self.assertEqual(re.findall(r'^  ([a-z0-9-]+)$', descriptions, re.M), list(TARGETS))
        self.assertEqual(set(FILES), set().union(*TARGETS.values()))

    def test_all_targets_and_existing_files(self):
        for target, keys in TARGETS.items():
            with self.subTest(target=target):
                for path in self.out.iterdir():
                    path.unlink()
                self.link.unlink(missing_ok=True)
                result = self.run_model(target, '--token', 'test-token')
                self.assertEqual(result.returncode, 0, result.stderr)
                for key in keys:
                    self.assertEqual((self.out / FILES[key]).read_bytes(), PAYLOAD)
                if keys[0] == 'MUSE_VISION_FILE':
                    self.assertFalse(self.link.is_symlink())
                    base = 'https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/'
                    self.assertEqual(self.log.read_text().splitlines()[-1], base + FILES[keys[0]])
                elif keys[0] == 'MUSE_DFLASH2_FILE':
                    self.assertFalse(self.link.is_symlink())
                    self.assertEqual(self.log.read_text().splitlines()[-1],
                                     'https://huggingface.co/Ninnix96/Muse-Glimmer-1.5-30B-DFlash2-GGUF'
                                     '/resolve/main/Muse-Glimmer-1.5-30B-DFlash2-Q2-600M.gguf')
                    self.assertIn('--mtp-draft 4 --mtp-margin 0', result.stdout)
                elif 'vision' in target:
                    self.assertFalse(self.link.is_symlink())
                    repo = {
                        'inkling2-mini-vision': 'unsloth/Inkling-2-Mini-GGUF',
                        'nemochonk-vision': 'unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF',
                        'qwen36-vision': 'unsloth/Qwen3.6-35B-A3B-GGUF',
                        'qwen38-vision': 'unsloth/Qwen3.8-27B-GGUF',
                        'qwen4-vision': 'unsloth/Qwen4-35B-A3B-GGUF',
                    }[target]
                    self.assertEqual(self.log.read_text().splitlines()[-1],
                                     f'https://huggingface.co/{repo}/resolve/main/mmproj-F16.gguf')
                elif target == 'inkling2-mini-dspark':
                    self.assertFalse(self.link.is_symlink())
                    self.assertEqual(self.log.read_text().splitlines()[-1],
                                     'https://huggingface.co/Ninnix96/Inkling-2-Mini-DSpark-GGUF'
                                     '/resolve/main/Inkling-2-Mini-DSpark-333M.gguf')
                elif target == 'nemochonk-mtp':
                    self.assertFalse(self.link.is_symlink())
                    self.assertEqual(self.log.read_text().splitlines()[-1],
                                     'https://huggingface.co/Ninnix96/NemoChonk-Nano-95B-A7B-Preview-MTP-GGUF'
                                     '/resolve/main/NemoChonk-Nano-95B-A7B-Preview-MTP-IQ2_XXS-350M.gguf')
                    self.assertIn('--mtp-draft 2 --mtp-margin 3', result.stdout)
                    self.assertIn('--mtp-draft 8 on the coordinator only', result.stdout)
                else:
                    self.assertEqual(self.link.resolve(), self.out / FILES[keys[0]])
                    if target in ('q36-q2', 'q36-q4'):
                        base = 'https://huggingface.co/Ninnix96/Qwen3.6-35B-A3B-gguf/resolve/main/'
                        self.assertEqual(self.log.read_text().splitlines()[-1], base + FILES[keys[0]])
                    elif target == 'q38-fn':
                        base = ('https://huggingface.co/Ninnix96/'
                                'Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-gguf/resolve/main/')
                        self.assertEqual(self.log.read_text().splitlines()[-2:],
                                         [base + FILES[key] for key in keys])
                    elif target in ('qwen4-35b', 'qwen4-35b-q4'):
                        folder = 'UD-IQ2_XXS' if target == 'qwen4-35b' else 'UD-Q4_K_M'
                        base = 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/'
                        self.assertEqual(self.log.read_text().splitlines()[-2:],
                                         [f'{base}{folder}/{FILES[keys[0]]}',
                                          f'{base}engram/{FILES[keys[1]]}'])
                    elif target == 'q38-27b':
                        self.assertIn('Enable the embedded MTP head with:', result.stdout)
                        self.assertEqual(self.log.read_text().splitlines()[-1],
                                         'https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF'
                                         '/resolve/main/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf')
                    elif target == 'q38-27b-q6':
                        self.assertEqual(self.log.read_text().splitlines()[-1],
                                         'https://huggingface.co/unsloth/Qwen3.8-27B-GGUF'
                                         '/resolve/main/Qwen3.8-27B-UD-Q6_K.gguf')
                    elif keys[0] == 'MUSE_FILE':
                        self.assertEqual(self.log.read_text().splitlines()[-1],
                                         'https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF'
                                         '/resolve/main/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf')
                    elif target == 'nemochonk':
                        self.assertEqual(self.log.read_text().splitlines()[-1],
                                         'https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF'
                                         '/resolve/main/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf')
                    elif target == 'inkling2-mini':
                        self.assertEqual(self.log.read_text().splitlines()[-1],
                                         'https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF'
                                         '/resolve/main/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf')
                calls = self.log.read_text()
                result = self.run_model(target)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count('Verifying SHA-256:'), len(keys))
                self.assertEqual(self.log.read_text(), calls)

    def test_companions_keep_link_and_show_matching_model(self):
        self.link.symlink_to('previous.gguf')
        for target, model in [('qwen38-vision', 'DENSE_FILE'),
                              ('nemochonk-mtp', 'NEMOCHONK_FILE'),
                              ('nemochonk-vision', 'NEMOCHONK_FILE'),
                              ('inkling2-mini-vision', 'INKLING_FILE'),
                              ('inkling2-mini-dspark', 'INKLING_FILE')]:
            with self.subTest(target=target):
                result = self.run_model(target)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(os.readlink(self.link), 'previous.gguf')
                self.assertIn(f'-m "{self.out / FILES[model]}"', result.stdout)
                self.assertIn(f'"{self.out / FILES[TARGETS[target][0]]}"', result.stdout)

    def test_qwen4_targets_share_engram(self):
        self.assertEqual(self.run_model('qwen4-35b').returncode, 0)
        first = self.log.read_text().splitlines()
        result = self.run_model('qwen4-35b-q4')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.log.read_text().splitlines()), len(first) + 1)
        self.assertEqual(self.link.resolve(), self.out / FILES['QWEN4_Q4_FILE'])

    def test_qwen4_upgrade(self):
        model = self.out / FILES['QWEN4_FILE']
        (self.out / FILES['QWEN4_ENGRAM_FILE']).write_bytes(PAYLOAD)
        model.write_bytes(b'X' + PREVIOUS[1:])
        self.assert_rejected(self.run_model('qwen4-35b'), 'Incorrect file size')
        self.assertFalse(self.log.exists())
        model.write_bytes(PREVIOUS)
        self.env['CURL_MODE'] = 'interrupt'
        self.assertEqual(self.run_model('qwen4-35b').returncode, 18)
        self.assertEqual(model.read_bytes(), PREVIOUS)
        del self.env['CURL_MODE']
        self.assertEqual(self.run_model('qwen4-35b').returncode, 0)
        self.assertEqual(model.read_bytes(), PAYLOAD)
        self.assertEqual(self.link.resolve(), model)
        self.assertEqual([Path(url).name for url in self.log.read_text().splitlines()], [model.name]*2)

    def test_bad_existing_files(self):
        out = self.out / FILES['Q2_FILE']
        for content, message in ((b'', 'Incorrect file size'),
                                 (PAYLOAD[:-1], 'Incorrect file size'),
                                 (b'X' + PAYLOAD[1:], 'Checksum mismatch')):
            with self.subTest(content=content):
                out.write_bytes(content)
                self.assert_rejected(self.run_model(), message)
                self.assertEqual(out.read_bytes(), content)
                self.assertFalse(self.log.exists())

    def test_bad_downloads_stay_partial(self):
        out = self.out / FILES['Q2_FILE']
        part = Path(str(out) + '.part')
        for mode, message in (('short', 'Incorrect file size'),
                              ('corrupt', 'Checksum mismatch')):
            with self.subTest(mode=mode):
                part.unlink(missing_ok=True)
                self.env['CURL_MODE'] = mode
                self.assert_rejected(self.run_model(), message)
                self.assertTrue(part.exists())
                self.assertFalse(out.exists())

    def test_interrupted_download_resumes(self):
        out = self.out / FILES['Q2_FILE']
        part = Path(str(out) + '.part')
        self.env['CURL_MODE'] = 'interrupt'
        self.assertEqual(self.run_model().returncode, 18)
        self.assertEqual(part.read_bytes(), PAYLOAD[:5])
        self.assertFalse(out.exists())
        self.assertFalse(self.link.is_symlink())
        del self.env['CURL_MODE']
        result = self.run_model()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(out.read_bytes(), PAYLOAD)
        self.assertFalse(part.exists())

    def test_corrupt_second_shard_preserves_model_link(self):
        first = self.out / FILES['FLASH_FILE']
        second = self.out / FILES['FLASH_NGRAM_FILE']
        first.write_bytes(PAYLOAD)
        second.write_bytes(b'X' + PAYLOAD[1:])
        self.link.symlink_to('previous.gguf')
        result = self.run_model('q38-fn')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Checksum mismatch', result.stderr)
        self.assertEqual(os.readlink(self.link), 'previous.gguf')
        self.assertFalse(self.log.exists())

    def test_aria2_sidecar_blocks_download(self):
        (self.out / (FILES['Q2_FILE'] + '.aria2')).touch()
        self.assert_rejected(self.run_model(), 'incomplete aria2 download')
        self.assertFalse(self.log.exists())

    def test_shasum_fallback_and_missing_hash_tool(self):
        (self.bin / 'sha256sum').unlink(missing_ok=True)
        shasum = shutil.which('shasum')
        if shasum:
            if not (self.bin / 'shasum').exists():
                (self.bin / 'shasum').symlink_to(shasum)
            result = self.run_model()
            self.assertEqual(result.returncode, 0, result.stderr)
            (self.bin / 'shasum').unlink()
            self.link.unlink()
            self.log.unlink()
        self.assert_rejected(self.run_model(), 'requires sha256sum or shasum')
        self.assertFalse(self.log.exists())


if __name__ == '__main__':
    unittest.main()
