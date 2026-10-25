# Rumooz G1 defense primer (1 Oct 2026)

Built from `Rumooz_FYP_Proposal_Final.docx` (8 sections, 15 tables, 7 figures) and the three papers in the lit folder (SMPL-X 2019, SGNify 2023, Flash & Hogan 1985).

## Proposal in one breath
Problem: ~9–10M deaf/HoH in Pakistan; interpreters are paid and scarce; the only PSL learning tool is a video dictionary with no feedback. Solution: one PSL recognition engine on the phone (MediaPipe landmarks → small GCN/transformer) powers (a) sign→text/speech, (b) learning with camera feedback, and later (c) speech/text→SMPL-X avatar from a sign bank, (d) video-call captions, (e) uploads. Staged: FYDP-I = signer-independent isolated recogniser + Live Translate + 3 learning units (MVS, G2 Jan 2027); FYDP-II = continuous sentences on DGSE corpus, avatar, calls, uploads.

## Three gaps claimed (3.6)
1. No peer-reviewed continuous PSL sentence recognition; no public PSL sentence corpus.
2. No PSL paper reports signer-independent accuracy.
3. No PSL learning tool gives feedback on the learner's own signing.

## Five objectives (4.1) → five modules (Table 9)
M1 recognition engine (Ali) · M2 data & corpus (Wania) · M3 translation & speech (shared) · M4 avatar & reverse (Waleed) · M5 app & learning (Waleed app/backend, Wania learning).

## Numbers to have memorised
- Efficient-Sign (PakSign, NUST): 52 signs, 5 signers, 89.3/90.5%, random split only.
- Targets (Table 11): isolated top-1 ≥75/85% signer-independent; +3/+5 pts over Efficient-Sign; WER ≤40/30%; latency ≤1.5/0.8 s; learning gain +10/+20; SUS ≥70/80; avatar ID ≥80/86%.
- Sources: PopSign LSTM 84.2% (unseen signers); SOTA CSLR WER 18–29%; SGNify 86.2% vs 90.9% real video; SUS 70 acceptable (Bangor 2009).
- Data: PakSign (existing) → team pilot 100 signs, 10+ signers × 5 reps, first 8 weeks → DGSE 100–200 signs, 50–100 sentence templates, 10–20 signers (FYDP-II).
- Cost PKR 236,000.

## How the three papers plug in
- SMPL-X = the avatar body (119 params: pose θ, shape β, expression ψ).
- SGNify = offline tool to fit SMPL-X motion to a dictionary video of one isolated sign, using symmetry (Eq.1) and hand-pose-invariance (Eq.2) priors. Builds the sign bank (M4, 200+ signs). Not real-time.
- Flash & Hogan = minimum-jerk formula θ(t)=θ₀+(θ_f−θ₀)(10τ³−15τ⁴+6τ⁵) for the "transition smoothing" between signs in 5.6 — the isolated→continuous step for avatar *production*. Continuous *recognition* is a different mechanism: Zuo, Wei & Mak 2024 online decoding over an isolated model + sliding window.

## Known soft spots to answer carefully
- 5.3 last line says decoding runs "on the phone and cloud" while 5.2 says recognition is on-device only → say: on-device for live, server for uploads.
- Abstract/Intro say "deaf and mute" → prefer "deaf and hard-of-hearing" verbally.
- "First PSL sentence corpus" → always say "to our knowledge".
- PakSign access not yet confirmed; SGNify not yet validated on PSL (priors are claimed language-universal via Eccarius & Brentari 2007).
- Text→gloss for Reverse Talk is rule-based first (SOV reorder + lexicon); words not in bank shown as text.
