#!/usr/bin/env python3
"""Serial live vision, cache isolation, and fixed-length API checks."""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib


def png(rgb):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    rows = (b'\0' + bytes(rgb) * 128) * 128
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 128, 128, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))


def cached(response):
    usage = response.get('usage', {})
    return (usage.get('cache_read_input_tokens', 0) +
            usage.get('prompt_tokens_details', {}).get('cached_tokens', 0) +
            usage.get('input_tokens_details', {}).get('cached_tokens', 0))


def visible(response):
    if 'choices' in response:
        return response['choices'][0].get('message', {}).get('content', '') or ''
    blocks = response.get('content', [])
    if 'output' in response:
        blocks = [b for item in response['output'] for b in item.get('content', [])]
    return ''.join(b.get('text', '') for b in blocks if b.get('type') in ('text', 'output_text'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path('./q36-server'))
    parser.add_argument('--model', default='gguf/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf')
    parser.add_argument('--vision', default='gguf/Qwen3.6-35B-A3B-mmproj-F16.gguf')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--slots', type=int, default=1)
    parser.add_argument('--ctx', type=int, default=16384)
    parser.add_argument('--prefill-chunk', type=int)
    parser.add_argument('--resident', action='store_true')
    parser.add_argument('--mtp', nargs='?', const=True, help='Use embedded MTP or a separate draft file')
    parser.add_argument('--pi', type=Path)
    parser.add_argument('--pi-api', action='append', choices=[
        'openai-completions', 'openai-responses', 'anthropic-messages'])
    args = parser.parse_args()
    if args.slots < 1 or (args.mtp and args.slots != 1):
        parser.error('--slots must be positive; --mtp requires one slot')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    cmd = [str(args.binary.resolve()), '--vulkan', '-m', str(Path(args.model).resolve()),
           '--vision', str(Path(args.vision).resolve()), '--ctx', str(args.ctx),
           '--host', '127.0.0.1', '--port', str(port),
           '--trace', str(out / 'trace.txt')]
    if not args.mtp:
        cmd += ['--batched-session', str(args.slots)]
    if not args.resident:
        cmd.append('--ssd-streaming')
    if args.prefill_chunk:
        cmd += ['--prefill-chunk', str(args.prefill_chunk)]
    if args.mtp:
        cmd.append('--mtp')
        if args.mtp is not True:
            cmd.append(args.mtp)
    (out / 'command.json').write_text(json.dumps(cmd))
    sequence = 0

    def request(api, body, status=200):
        nonlocal sequence
        sequence += 1
        (out / f'{sequence:02d}-request.json').write_text(json.dumps(body))
        req = urllib.request.Request(base + api, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=240) as response:
                code, data = response.status, response.read()
        except urllib.error.HTTPError as error:
            code, data = error.code, error.read()
        (out / f'{sequence:02d}-response.json').write_bytes(data)
        assert code == status, (api, code, data[:1000])
        return json.loads(data)

    images = {}
    for name, color in [('red', (255, 0, 0)), ('blue', (0, 0, 255))]:
        data = png(color)
        (out / f'{name}.png').write_bytes(data)
        images[name] = base64.b64encode(data).decode()

    def image_part(color, api):
        if api == 'anthropic':
            return {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': images[color]}}
        return {'type': 'input_image' if api == 'responses' else 'image_url',
                'image_url': 'data:image/png;base64,' + images[color]}

    with (out / 'server.log').open('w') as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while True:
                assert process.poll() is None, 'server exited; see server.log'
                try:
                    with urllib.request.urlopen(base + '/v1/models', timeout=1) as response:
                        model = json.load(response)['data'][0]['id']
                        break
                except (OSError, urllib.error.URLError):
                    assert time.monotonic() < deadline, 'server startup timed out'
                    time.sleep(0.2)
            nano = model == 'nemochonk-nano-95b-a7b'
            if nano or model == 'muse-glimmer-1.5':
                fixtures = Path(__file__).with_name('vision-fixtures')
                for name in ('spatial', 'text'):
                    images[name] = base64.b64encode((fixtures / (name + '.png')).read_bytes()).decode()

                maps = Path(f'/proc/{process.pid}/maps')
                if maps.exists():
                    assert str(Path(args.vision).resolve()) not in maps.read_text(), 'projector still mapped at startup'

                def vision_chat(parts, limit=192, **options):
                    content = [{'type': 'text', 'text': p} if isinstance(p, str) else p for p in parts]
                    return request('/v1/chat/completions', {
                        'messages': [{'role': 'system', 'content': 'Be concise.'},
                                     {'role': 'user', 'content': content}],
                        'max_tokens': limit, 'temperature': 0, 'reasoning_effort': 'none', **options})

                def image_start(index):
                    lines = (out / 'server.log').read_text()
                    return int(re.findall(rf'vision image={index} start=(\d+)', lines)[-1])

                prompt = 'Name the colors and shapes at top left, top right and bottom.'
                shapes = vision_chat([image_part('spatial', 'chat'), prompt])
                answer = visible(shapes).lower()
                assert all(x in answer for x in ('blue', 'circle', 'red', 'triangle', 'green', 'square')), answer
                ticket = vision_chat([image_part('text', 'chat'), 'Read the access code.'])
                assert 'MINT-731' in visible(ticket).upper(), ticket
                assert cached(ticket) < image_start(0), 'different image reused a conditioned prefix'
                red, blue = image_part('red', 'chat'), image_part('blue', 'chat')
                pair = ['First: ', red, ' Second: ', blue, ' Name the colors in order.']
                both = vision_chat(pair)
                answer = visible(both).lower()
                assert 0 <= answer.find('red') < answer.find('blue'), answer
                if not nano:
                    second = image_start(1)
                    changed = vision_chat(pair[:3] + [red, pair[-1]], 1)
                    assert cached(changed) == second - 1, 'same pad tokens, different pixels'
                    removed = vision_chat(pair[:3] + ['none'], 1)
                    assert image_start(0) < cached(removed) <= second - 1, 'removed only second image'
                swapped = vision_chat(['First: ', blue, ' Second: ', red, pair[-1]])
                answer = visible(swapped).lower()
                assert cached(swapped) < image_start(0) and 0 <= answer.find('blue') < answer.find('red'), swapped
                if nano:
                    assert 'vision embedding cache hit' in (out / 'server.log').read_text()
                    if maps.exists():
                        assert str(Path(args.vision).resolve()) not in maps.read_text(), 'projector still mapped'
                    print('PASS Nano spatial, OCR, image order, identity and embedding reuse')
                    return
                repeated = vision_chat([image_part('text', 'chat'), 'What is the train number?'])
                assert '482' in visible(repeated), repeated
                assert 'vision embedding cache hit' in (out / 'server.log').read_text()

                # Only a matching pending call can continue the live image context.
                endpoint = '/v1/chat/completions'
                tool = {'type': 'function', 'function': {
                    'name': 'checkpoint', 'description': 'Get the second image.',
                    'parameters': {'type': 'object', 'properties': {}}}}
                prompt = ('Call checkpoint once with empty arguments to get the second image. '
                          'After it finishes, name the colors of the two images in order.')
                body = {'messages': [{'role': 'user', 'content': [
                            image_part('red', 'chat'), {'type': 'text', 'text': prompt}]}],
                        'tools': [tool], 'max_tokens': 192, 'temperature': 0, 'reasoning_effort': 'none'}
                first = request(endpoint, body)
                calls = first['choices'][0]['message'].get('tool_calls', [])
                assert len(calls) == 1 and calls[0]['function']['name'] == 'checkpoint', first
                body['messages'] = [{'role': 'tool', 'tool_call_id': calls[0]['id'], 'content': [
                    image_part('blue', 'chat'), {'type': 'text', 'text': 'Now name both colors in order.'}]}]
                continued = request(endpoint, body)
                answer = visible(continued).lower()
                assert cached(continued) > 0 and 0 <= answer.find('red') < answer.find('blue'), continued
                body['messages'][0]['tool_call_id'] = 'unrecognized-call-id'
                unknown = request(endpoint, body)
                assert cached(unknown) < image_start(0), 'unrecognized call reused image history'

                # The first embedding is still temporary when the second decode fails.
                bad = {'type': 'image_url', 'image_url': 'data:image/png;base64,YmFk'}
                request(endpoint, {'messages': [{'role': 'user', 'content': [red, bad]}]}, 400)
                log = (out / 'server.log').read_text().rsplit('vision embedding ', 1)[-1]
                assert 'released active_embeddings=0 active_bytes=0' in log, log

                # Overwrite both the prefill margin and the end of the last prompt.
                # A retry now needs the saved window, including DFlash when enabled.
                if args.ctx >= 4096:
                    prefix = [red, ' wind water rain snow light day' * 430]
                    long = vision_chat(prefix + [' List the numbers from one to a thousand.'], 520, ignore_eos=True)
                    edited = vision_chat(prefix + [' Name the color in one word.'])
                    assert cached(edited) >= long['usage']['prompt_tokens'] - 24, edited
                    assert 'red' in visible(edited).lower(), edited
                    log = (out / 'server.log').read_text().rsplit('prompt start', 1)[-1]
                    assert 'window=saved' in log and 'embedding=hit kv=reused' in log, log
                if maps.exists():
                    assert str(Path(args.vision).resolve()) not in maps.read_text(), 'projector still mapped after encode'
                print('PASS Muse spatial, OCR, image identity, interleaved images, embedding reuse and tool results')
                return
            qwen4 = model == 'qwen4-35b-a3b'
            # Inkling counts its private reasoning against the output limit.
            inkling = model == 'inkling-2-mini'
            answer_tokens = 512 if inkling else 16
            question = 'Name the dominant color of the most recent image. Answer with one lowercase word.'
            for api, endpoint, key, limit in [('chat', '/v1/chat/completions', 'messages', 'max_tokens'),
                                               ('responses', '/v1/responses', 'input', 'max_output_tokens'),
                                               ('anthropic', '/v1/messages', 'messages', 'max_tokens')]:
                text_type = 'input_text' if api == 'responses' else 'text'
                messages = [{'role': 'user', 'content': [image_part('red', api), {'type': text_type, 'text': question}]}]
                body = {key: messages, limit: answer_tokens, 'temperature': 0, 'think': False,
                        'model': model + '-nothink'}
                first = request(endpoint, body)
                assert 'red' in visible(first).lower(), (api, visible(first))
                messages += [{'role': 'assistant', 'content': visible(first)},
                             {'role': 'user', 'content': 'Repeat that color. One word.'}]
                continued = request(endpoint, body)
                assert 'red' in visible(continued).lower(), (api, visible(continued))
                assert cached(continued) > 0, (api, 'lost matching vision prefix', continued.get('usage'))
                # Force a fresh text frontier, then replay the same conditioned conversation.
                request('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Say OK.'}],
                                                'max_tokens': 1, 'temperature': 0, 'think': False})
                fresh = request(endpoint, body)
                assert visible(fresh) == visible(continued), (api, 'fresh/reused output mismatch')
                # Identical pad tokens with different pixels must rebuild.
                messages[0]['content'][0] = image_part('blue', api)
                messages[1]['content'] = 'blue'
                changed = request(endpoint, body)
                assert cached(changed) == 0, (api, 'reused an image with a different identity')
                assert 'blue' in visible(changed).lower(), (api, visible(changed))
                messages += [{'role': 'assistant', 'content': visible(changed)},
                             {'role': 'user', 'content': [image_part('red', api), {'type': text_type, 'text': question}]}]
                added = request(endpoint, body)
                assert cached(added) > 0, (api, 'new image lost old conditioned prefix')
                assert 'red' in visible(added).lower(), (api, visible(added))
                fixed = {key: [{'role': 'user', 'content': 'Reply OK.'}], limit: 8,
                         'think': False, 'temperature': 0, 'ignore_eos': True}
                response = request(endpoint, fixed)
                usage = response['usage']
                assert usage.get('completion_tokens', usage.get('output_tokens')) == 8, (api, usage)
                fixed['temperature'] = 0.5
                request(endpoint, fixed, 400)
                print('PASS', api, 'image identity, prefix append, fresh replay, fixed length', flush=True)
            if qwen4 and args.ctx >= 4096:
                # Grow the rotary-position cache after encoding the image and cross the QSA threshold.
                body = {'messages': [{'role': 'user', 'content': [image_part('blue', 'chat'), {
                    'type': 'text', 'text': 'This is background context, irrelevant to the question. ' * 260 + question,
                }]}], 'max_tokens': 16, 'temperature': 0, 'think': False}
                long = request('/v1/chat/completions', body)
                assert long['usage']['prompt_tokens'] > 2048 and 'blue' in visible(long).lower(), long
                print('PASS Qwen4 image followed by more than 2k tokens', flush=True)
            # Tool results carrying images exercise coding-client request shapes.
            for api, endpoint, key, limit in [('responses', '/v1/responses', 'input', 'max_output_tokens'),
                                               ('anthropic', '/v1/messages', 'messages', 'max_tokens')]:
                text = {'type': 'input_text' if api == 'responses' else 'text', 'text': question}
                if api == 'responses':
                    messages = [{'type': 'function_call', 'name': 'read', 'call_id': 'image-test', 'arguments': '{}'},
                                {'type': 'function_call_output', 'call_id': 'image-test', 'output': [image_part('blue', api), text]}]
                else:
                    messages = [{'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'image-test', 'name': 'read', 'input': {}}]},
                                {'content': [{'type': 'tool_result', 'tool_use_id': 'image-test', 'content': [image_part('blue', api), text]}], 'role': 'user'}]
                response = request(endpoint, {key: messages, limit: answer_tokens, 'temperature': 0, 'think': False})
                assert 'blue' in visible(response).lower(), (api, visible(response))
                print('PASS', api, 'image tool result', flush=True)
            # A complete pending call-ID set authenticates a tool-only continuation.
            for api, endpoint, key, limit in [('chat', '/v1/chat/completions', 'messages', 'max_tokens'),
                                               ('responses', '/v1/responses', 'input', 'max_output_tokens'),
                                               ('anthropic', '/v1/messages', 'messages', 'max_tokens')]:
                schema = {'name': 'checkpoint', 'description': 'Complete the required checkpoint.',
                          'parameters': {'type': 'object', 'properties': {}}}
                if api == 'chat':
                    tool = {'type': 'function', 'function': schema}
                elif api == 'responses':
                    tool = {'type': 'function', **schema}
                else:
                    tool = {'name': schema['name'], 'description': schema['description'],
                            'input_schema': schema['parameters']}
                text_type = 'input_text' if api == 'responses' else 'text'
                for add_image in (False, True):
                    prompt = 'Call checkpoint with empty arguments once. After it finishes, name the dominant color of the most recent image in one word.'
                    if qwen4:
                        prompt = ('Your next action must be a checkpoint tool call with empty arguments. '
                                  'The checkpoint must finish before you may answer any question. '
                                  'Do not output an answer before you call checkpoint. '
                                  'After the tool result, name the dominant color of the most recent image. '
                                  'Use the image from the checkpoint tool if it provides an image, otherwise use my image.')
                    body = {key: [{'role': 'user', 'content': [image_part('red', api),
                                                               {'type': text_type, 'text': prompt}]}],
                            'tools': [tool], limit: 512 if inkling else 128, 'temperature': 0, 'think': qwen4}
                    first = request(endpoint, body)
                    if api == 'chat':
                        calls = first['choices'][0]['message'].get('tool_calls', [])
                        call_ids = [c['id'] for c in calls]
                    elif api == 'responses':
                        calls = [c for c in first.get('output', []) if c['type'] == 'function_call']
                        call_ids = [c['call_id'] for c in calls]
                    else:
                        calls = [c for c in first.get('content', []) if c['type'] == 'tool_use']
                        call_ids = [c['id'] for c in calls]
                    assert len(call_ids) == 1, (api, 'checkpoint tool not called', first)
                    result = 'Checkpoint completed. Answer the original color question with one word; do not call tools again.'
                    if qwen4:
                        result = ('Checkpoint complete. Look at the new image attached to this tool result. '
                                  'Answer with only the dominant color of this new image. Ignore the earlier image.'
                                  if add_image else
                                  'Checkpoint complete. Answer with only the dominant color of the image from the user.')
                    parts = ([image_part('blue', api)] if add_image else []) + [{'type': text_type, 'text': result}]
                    def tool_result(call_id):
                        if api == 'chat':
                            return {'role': 'tool', 'tool_call_id': call_id, 'content': parts}
                        if api == 'responses':
                            return {'type': 'function_call_output', 'call_id': call_id, 'output': parts}
                        return {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': call_id, 'content': parts}]}
                    body[key] = [tool_result(call_ids[0])]
                    continued = request(endpoint, body)
                    assert cached(continued) > 0, (api, 'tool-only request lost its authenticated image context')
                    expected = 'blue' if add_image else 'red'
                    assert expected in visible(continued).lower(), (api, expected, continued)
                    body[key] = [tool_result('unrecognized-call-id')]
                    cold = request(endpoint, body)
                    assert cached(cold) == 0, (api, 'unknown call ID reused a private image context')
                print('PASS', api, 'authenticated tool-only history, new image, unknown-ID isolation', flush=True)
            bad = {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': 'data:image/png;base64,YmFk'}]}]}
            response = request('/v1/chat/completions', bad, 400)
            assert 'image' in json.dumps(response).lower(), response
            print('PASS invalid image rejected', flush=True)
            if args.pi:
                subprocess.run(['python3', str(Path(__file__).with_name('test_server_vision_agent.py').resolve()),
                                '--url', base, '--pi', str(args.pi.resolve()),
                                '--output', str(out / 'pi')] +
                               [arg for api in args.pi_api or [] for arg in ('--api', api)],
                               check=True, timeout=1900)
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    assert 'vision embedding cache hit' in (out / 'server.log').read_text()


if __name__ == '__main__':
    main()
