import { useMemo, useState } from 'react'
import * as THREE from 'three'
import type { VRMHumanBoneName } from '@pixiv/three-vrm'
import { REQUIRED_BONES, idlePose, type Pose } from '../player'
import { useAvatarStage } from './useAvatarStage'

type Q = [number, number, number, number]
const e = (x: number, y: number, z: number): Q => {
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(x, y, z))
  return [q.x, q.y, q.z, q.w]
}

/** Hand-made test poses: if these look right, the rig and bone directions are correct. */
function testPose(kind: string): Pose {
  if (kind === 'tpose') return { bones: {}, expressions: {} }
  if (kind === 'idle') return idlePose()
  const bones: Pose['bones'] = {
    // right forearm raised in front of the chest, palm facing the viewer
    rightUpperArm: e(0, 0, 1.25), rightLowerArm: e(0, 1.9, 0), rightHand: e(-1.4, 0, 0),
    leftUpperArm: e(0, 0, -1.2), leftLowerArm: e(0, -0.25, 0),
  }
  const curl = kind === 'fist' ? 1.4 : kind === 'point' ? 1.4 : 0
  for (const f of ['Index', 'Middle', 'Ring', 'Little']) {
    const c = kind === 'point' && f === 'Index' ? 0 : curl
    bones[`right${f}Proximal`] = e(0, 0, c)
    bones[`right${f}Intermediate`] = e(0, 0, c)
    bones[`right${f}Distal`] = e(0, 0, c * 0.7)
  }
  if (kind !== 'open') bones.rightThumbProximal = e(0, -0.6, 0.4)
  const expressions: Record<string, number> = kind === 'open' ? { happy: 0.7 } : kind === 'fist' ? { surprised: 0.6 } : {}
  return { bones, expressions }
}

export default function AvatarTest() {
  const { ref, vrm, seq, status } = useAvatarStage()
  const [pose, setPose] = useState('idle')

  const rig = useMemo(() => {
    if (!vrm) return null
    const missing = REQUIRED_BONES.filter((b) => !vrm.humanoid.getNormalizedBoneNode(b as VRMHumanBoneName))
    const expressions = Object.keys(vrm.expressionManager?.expressionMap ?? {})
    return { missing, expressions, version: vrm.meta?.metaVersion ?? '?' }
  }, [vrm])

  const show = (k: string) => { setPose(k); seq?.show(testPose(k)) }

  return (
    <div className="layout">
      <div className="viewport">
        <div className="canvas-host" ref={ref} />{status && <div className="overlay">{status}</div>}</div>
      <div className="panel">
        <section>
          <h3>Test poses</h3>
          <div className="grid">
            {[['tpose', 'Rest (T-pose)'], ['idle', 'Arms down'], ['open', 'Open hand'], ['fist', 'Fist'], ['point', 'Point']]
              .map(([k, label]) => (
                <button key={k} className={pose === k ? 'active' : ''} disabled={!seq} onClick={() => show(k)}>{label}</button>
              ))}
          </div>
          <p className="muted">Expected: “Open hand / Fist / Point” raise the right hand in front of the chest with
            the palm towards you, and only the fingers change. Drag to rotate the view, scroll to zoom.</p>
        </section>
        {rig && (
          <section>
            <h3>Rig check</h3>
            <p>VRM version: {rig.version}</p>
            <p className={rig.missing.length ? 'bad' : 'ok'}>
              {rig.missing.length ? `Missing bones: ${rig.missing.join(', ')}` : `All ${REQUIRED_BONES.length} bones found ✓`}
            </p>
            <p className="muted">Expressions: {rig.expressions.join(', ') || 'none'}</p>
          </section>
        )}
      </div>
    </div>
  )
}
