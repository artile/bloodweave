// Guard the edit against changes to the saved model runs and to the encode.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';

const read = path => readFileSync(new URL(path, import.meta.url), 'utf8');
const runs = JSON.parse(read('../demos/runs.js').trim().replace(/^const runs = /, '').replace(/;$/, ''));
const pick = id => runs.find(r => r.demo.id === id);
const a = pick('alarm'), b = pick('impact');
assert.deepEqual(a.demo.items, b.demo.items);
assert.match(a.demo.items[0], /logo .*two pixels off/);
assert.match(a.demo.items[3], /No rush.*charging every card twice/);
const film = read('weave.blood.inc');
for (const {demo, result} of [a, b]) {
  const positions = demo.items.map((_, i) => result.ranking.indexOf(i));
  assert.ok(film.includes(`let ${demo.id}: [u64; 5] = [${positions.join(', ')}]`));
}
assert.equal(a.result.ranking[0], 0);
assert.equal(b.result.ranking[4], 0);
assert.equal(b.result.ranking[0], 3);
assert.deepEqual(JSON.parse(read('../policy.json')).map(s => s.split(' ')[0]), ['Cut','Raise','Keep']);
assert.ok(film.includes('A favors tighter monetary policy than B'));
assert.ok(film.includes('[1, 2, 0]'));
if (process.argv[2]) {
  const file = process.argv[2];
  const {streams} = JSON.parse(execFileSync('ffprobe', ['-v','error','-show_streams','-of','json',file]));
  const v = streams.find(s => s.codec_type === 'video');
  const s = streams.find(s => s.codec_type === 'audio');
  assert.deepEqual([v.codec_name, v.width, v.height, v.r_frame_rate, +v.nb_frames],
    ['h264', 1920, 1080, '60/1', 1920]);
  assert.equal(s.codec_name, 'aac');
  assert.equal(s.channels, 2);
  assert.ok(Math.abs(s.duration - 32) < 0.1);
  execFileSync('ffmpeg', ['-v','error','-xerror','-i',file,'-f','null','-']);
}
