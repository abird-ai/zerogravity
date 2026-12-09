//! Independent one-query calls over each root's actual history.
use super::*;
use crate::source_attention::rows::members::{
    MemberKv, launch_active_members, launch_append_members,
};

const B: usize = 8;
const CAP: usize = 260;
const KV: usize = 2 * 256;
const Q: usize = 4 * 256;
const PLANE: usize = CAP * KV;
const GUARD: usize = 64;
const START: [usize; 2] = [GUARD, 2 * GUARD + PLANE];
const POISON: f32 = f32::from_bits(0x7fc1_0000);

fn view(h: &Handle, start: usize, words: usize) -> Handle {
    h.clone()
        .offset_start((start * 4) as u64)
        .offset_end(h.size_in_used() - ((start + words) * 4) as u64)
}

struct Cache {
    backing: Handle,
    planes: [Handle; 2],
    expected: Vec<f32>,
}
impl Cache {
    fn new(client: &Client, expected: Vec<f32>) -> Self {
        let backing = client.create_from_slice(f32::as_bytes(&expected));
        let planes = START.map(|start| view(&backing, start, PLANE));
        Self {
            backing,
            planes,
            expected,
        }
    }
    fn member(&self, base: usize) -> MemberKv<'_> {
        MemberKv {
            base,
            keys: &self.planes[0],
            values: &self.planes[1],
        }
    }
    fn check(&self, client: &Client, label: &str, id: usize) {
        let bytes = client.read_one(self.backing.clone()).unwrap();
        let words = u32::from_bytes(&bytes);
        assert_eq!(words.len(), self.expected.len());
        if let Some(i) = words
            .iter()
            .zip(&self.expected)
            .position(|(&a, &b)| a != b.to_bits())
        {
            assert_eq!(
                words[i],
                self.expected[i].to_bits(),
                "{label} member={id} word={i}"
            );
        }
    }
}

#[test]
#[ignore = "physical cached attention differential on approved X2 gfx1151"]
fn cached_members_match_private_histories() {
    let client = x2_client();
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let read = |h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    let flag = || client.create_from_slice(u32::as_bytes(&[0x40]));
    let g = Geometry::new(Q / 256, KV / 256, CAP).unwrap();
    let scratch = g.scratch_words().map(|n| client.empty(n * 4));
    let score_words = B * (Q / 256) * CAP;
    let scores_backing = upload(&vec![POISON; score_words + 2 * GUARD]);
    let scores = view(&scores_backing, GUARD, score_words);
    let zero = upload(&[0.0]);
    let mut sample = samples(42);
    let blank = || vec![POISON; 2 * PLANE + 3 * GUARD];
    let mut bases = [47, 0, 31, 7, 8, 253, 256, 257];
    let mut roots = bases.map(|base| {
        let mut data = blank();
        for i in 0..base * KV {
            data[START[0] + i] = sample();
            data[START[1] + i] = value(i + i / KV, &mut sample);
        }
        Cache::new(&client, data)
    });

    const OFFSET: usize = Q * 2 + KV;
    const STRIDE: usize = OFFSET + KV;
    const WITHHELD: usize = 4;
    for (step, (rows, order)) in [(2, [0, 1, 2, 3, 4, 5, 6, 7]), (1, [6, 4, 0, 7, 1, 2, 5, 3])]
        .into_iter()
        .enumerate()
    {
        let mut next = bases.map(|_| Cache::new(&client, blank()));
        let mut q: Vec<_> = (0..B * rows * Q).map(|_| sample()).collect();
        let k: Vec<_> = (0..B * rows * KV).map(|_| sample()).collect();
        let mut packed = vec![POISON; B * rows * STRIDE];
        for (m, row) in packed.chunks_exact_mut(STRIDE).enumerate() {
            for (c, dst) in row[OFFSET..].iter_mut().enumerate() {
                *dst = value(m + c, &mut sample);
            }
        }
        // Only one active value is nonfinite. Check append and PV independently:
        // a sticky failure from append must not hide a missing PV certificate.
        if step == 1 {
            q[(B - 1) * rows * Q..].fill(0.0); // uniform positive p; no 0 * inf
            packed[B * rows * STRIDE - 1] = f32::INFINITY;
        }
        let query = upload(&q);
        let key = upload(&k);
        let packed_input = upload(&packed);
        let out = upload(&vec![POISON; B * rows * Q + 2 * GUARD]);
        let [append_status, attention_status] = [(); 2].map(|_| flag());
        assert_eq!(
            launch_append_members(
                &client,
                CAP,
                KV,
                STRIDE,
                OFFSET,
                rows,
                &order.map(|id| roots[id].member(bases[id])),
                &order.map(|id| next[id].planes.each_ref()),
                &key,
                &packed_input,
                &append_status,
                false,
                None
            )
            .unwrap(),
            Some(1)
        );
        assert_eq!(
            launch_active_members(
                &client,
                g,
                rows,
                &order.map(|id| next[id].member(bases[id])),
                &query,
                &view(&out, GUARD, B * rows * Q),
                &scores,
                &attention_status,
                &zero
            )
            .unwrap(),
            Some(2 * rows)
        );
        let status = 0x40 | if step == 1 { NONFINITE_VALUE } else { 0 };
        assert_eq!(read(append_status), [status]);
        assert_eq!(read(attention_status), [status]);
        let actual = read(out);
        assert!(
            actual[..GUARD]
                .iter()
                .chain(&actual[GUARD + B * rows * Q..])
                .all(|&w| w == POISON.to_bits())
        );

        for (m, id) in order.into_iter().enumerate() {
            let base = bases[id];
            let n = (base + rows) * KV;
            let prev = &roots[id];
            let cand = &mut next[id];
            // Host transport oracle, not the append body shared by both GPU paths.
            let current_values = (0..rows)
                .flat_map(|r| {
                    let off = (m * rows + r) * STRIDE + OFFSET;
                    packed[off..off + KV].iter().copied()
                })
                .collect::<Vec<_>>();
            let private_kv = [
                (&k[m * rows * KV..(m + 1) * rows * KV], START[0]),
                (&current_values[..], START[1]),
            ]
            .map(|(current, start)| {
                let plane = &mut cand.expected[start..start + PLANE];
                plane[..base * KV].copy_from_slice(&prev.expected[start..start + base * KV]);
                plane[base * KV..n].copy_from_slice(current);
                plane[n..].fill(0.0);
                upload(&plane[..n])
            });
            // The reference sees only the independently reconstructed prefix,
            // and uses the original capacity-pitched QK/softmax/PV kernels.
            let private_query = upload(&q[m * rows * Q..(m + 1) * rows * Q]);
            let expected = client.empty(rows * Q * 4);
            let status = flag();
            launch(
                &client,
                g,
                base,
                rows,
                &private_query,
                &private_kv[0],
                &private_kv[1],
                &expected,
                scratch.each_ref(),
                &status,
                &zero,
            )
            .unwrap();
            let bad = step == 1 && m == B - 1;
            assert_eq!(read(status), [0x40 | if bad { NONFINITE_VALUE } else { 0 }]);
            let private = read(expected);
            for (i, &word) in private.iter().enumerate() {
                assert_eq!(
                    actual[GUARD + m * rows * Q + i],
                    word,
                    "step={step} member={id} context[{i}]"
                );
            }
            cand.check(&client, "candidate and +0 tail", id);
            prev.check(&client, "unchanged prior", id);
        }
        if step == 0 {
            for (id, cand) in next.into_iter().enumerate() {
                // Retry this member from its old root, not its computed candidate.
                if id != WITHHELD {
                    roots[id] = cand;
                    bases[id] += rows;
                }
            }
        }
    }
    let tape = read(scores_backing);
    assert!(
        tape[..GUARD]
            .iter()
            .chain(&tape[GUARD + score_words..])
            .all(|&w| w == POISON.to_bits())
    );
}
