import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { Clip, Sequencer } from '../player'
import type { SignLibrary } from '../signSources'
import { planSentence, sliceSentence, toSentences, type SentencePlan } from '../document/readAlong'

/**
 * Read-along for the user view (src/user/UserView.tsx): signs a document one sentence at a time and says which
 * sentence / sign is playing, so the text can be highlighted. Same steps as the testing Document reader
 * (src/pages/DocumentReader.tsx), with filler words left out, PSL word order as chosen in Settings,
 * and a real pause (the avatar holds still and carries on from the same spot).
 */
const SENTENCE_GAP = 0.35   // seconds between sentences

export function useReadAlong(seq: Sequencer | undefined, lib: SignLibrary | null, clipOf: (file: string) => Promise<Clip>, variant: number, pslOrder = true) {
  const [paras, setParas] = useState<string[] | null>(null)
  const sentences = useMemo(() => (paras ? toSentences(paras) : []), [paras])
  const plans = useMemo<SentencePlan[]>(() => (lib
    ? sentences.map((s) => planSentence(s, lib.index, lib.lookup, { variant, dropFillers: true, pslOrder })) : []),
  [sentences, lib, variant, pslOrder])
  const paragraphs = useMemo(() => {
    const out: number[][] = []
    for (const s of sentences) (out[s.para] ??= []).push(s.id)
    return out.filter(Boolean)
  }, [sentences])

  const [cur, setCur] = useState(0)              // sentence being signed
  const [step, setStep] = useState(-1)           // sign within it (index into plan.steps)
  const [playing, setPlaying] = useState(false)
  const [paused, setPaused] = useState(false)
  const [loading, setLoading] = useState(false)
  const [now, setNow] = useState<Clip | null>(null)
  const [error, setError] = useState('')
  const [finished, setFinished] = useState(false)   // the whole document has been signed
  const [playPlan, setPlayPlan] = useState<{ sid: number; plan: SentencePlan } | null>(null)

  const run = useRef(0)              // bumps on every new play/stop, so stale async work is ignored
  const gapTimer = useRef(0)
  const pausedRef = useRef(false)
  const resumeAt = useRef<number | null>(null)   // paused between sentences: the sentence to go on with
  const latest = useRef({ plans, sentences, lib, variant, pslOrder })
  latest.current = { plans, sentences, lib, variant, pslOrder }

  const setPause = (p: boolean) => { pausedRef.current = p; setPaused(p) }

  const stop = useCallback(() => {
    run.current++
    window.clearTimeout(gapTimer.current)
    seq?.stop()
    setPlaying(false)
    setPause(false)
    setLoading(false)
    resumeAt.current = null
  }, [seq])

  /** sign sentence i (from its token `fromToken` when a word was tapped), then the next ones */
  const playFrom = useCallback(async (i: number, fromToken = 0) => {
    if (!seq) return
    const id = ++run.current
    window.clearTimeout(gapTimer.current)
    setPause(false)
    resumeAt.current = null
    const { plans, sentences, lib, variant, pslOrder } = latest.current
    if (i >= sentences.length) { setPlaying(false); setStep(-1); setNow(null); setCur(Math.max(sentences.length - 1, 0)); setFinished(true); return }
    setFinished(false)
    setCur(i)
    setStep(-1)
    setPlaying(true)
    setError('')
    let plan = plans[i]
    const s = sentences[i]
    if (plan && fromToken > 0 && lib && s.aligned) {
      // re-plan the rest of the sentence; its word ranges are shifted back onto the whole sentence
      const { sub, offset } = sliceSentence(s, fromToken)
      const p = planSentence(sub, lib.index, lib.lookup, { variant, dropFillers: true, pslOrder })
      plan = { ...p, ranges: p.ranges.map(([a, b]) => [a + offset, b + offset] as [number, number]) }
    }
    setPlayPlan(plan ? { sid: i, plan } : null)
    if (!plan || !plan.files.length) {   // nothing to sign here (only filler words): go on
      gapTimer.current = window.setTimeout(() => { if (run.current === id) playFrom(i + 1) }, 200)
      return
    }
    setLoading(true)
    let clips: Clip[]
    try {
      clips = await Promise.all(plan.files.map((f) => clipOf(f)))
    } catch (e) {
      if (run.current !== id) return
      setError(`Could not load a sign (${(e as Error).message}).`)
      setPlaying(false)
      setLoading(false)
      return
    }
    if (run.current !== id) return
    setLoading(false)
    plans[i + 1]?.files.forEach((f) => { clipOf(f).catch(() => {}) })   // fetch the next sentence while this one plays
    const pl = plan
    seq.onProgress = (k, clip) => { if (run.current === id) { setStep(pl.fileStep[k]); setNow(clip) } }
    seq.onEnd = () => {
      if (run.current !== id) return
      setStep(-1)
      gapTimer.current = window.setTimeout(() => { if (run.current === id) playFrom(i + 1) }, SENTENCE_GAP * 1000)
    }
    seq.play(clips)
    if (pausedRef.current) seq.pause()   // paused while the signs were loading
  }, [seq, clipOf])

  function pause() {
    if (!playing || !seq) return
    if (seq.isPlaying) seq.pause()
    else { window.clearTimeout(gapTimer.current); resumeAt.current = cur + 1 }   // between two sentences
    setPause(true)
  }
  function resume() {
    if (!seq) return
    if (seq.isPaused) { seq.resume(); setPause(false) }
    else if (resumeAt.current != null) playFrom(resumeAt.current)
    else setPause(false)
  }
  const toggle = () => (playing ? (paused ? resume() : pause()) : playFrom(finished ? 0 : cur))
  function go(i: number) {
    const j = Math.min(Math.max(i, 0), Math.max(sentences.length - 1, 0))
    if (playing) playFrom(j)
    else { setCur(j); setStep(-1); setPlayPlan(null); setFinished(false) }
  }

  /** show a document (its paragraphs) at the first sentence; nothing plays until play / a sentence is tapped */
  const open = useCallback((paragraphs: string[]) => {
    stop()
    setParas(paragraphs)
    setCur(0); setStep(-1); setNow(null); setPlayPlan(null); setError(''); setFinished(false)
  }, [stop])
  const close = useCallback(() => { stop(); setParas(null); setNow(null); setPlayPlan(null) }, [stop])

  // a new plan (e.g. one hand -> two hands) stops playback; leaving the page stops it too
  useEffect(() => { stop(); setStep(-1); setPlayPlan(null) }, [plans, stop])
  useEffect(() => stop, [stop])

  const plan = playPlan && playPlan.sid === cur ? playPlan.plan : plans[cur]
  const active = plan && step >= 0 ? plan.ranges[step] : null
  return {
    paras, sentences, paragraphs, plans, plan, active, cur, step, playing, paused, loading, now, error, finished,
    open, close, playFrom, stop, toggle, go,
  }
}
