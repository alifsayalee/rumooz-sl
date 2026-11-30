import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { VRMLoaderPlugin, VRMUtils, type VRM } from '@pixiv/three-vrm'

/** Load a .vrm file (VRM 0.x or 1.0) and prepare it for animation. */
export async function loadAvatar(url: string, onProgress?: (fraction: number) => void): Promise<VRM> {
  const loader = new GLTFLoader()
  loader.register((parser) => new VRMLoaderPlugin(parser))
  const gltf = await loader.loadAsync(url, (e) => {
    if (onProgress && e.total) onProgress(e.loaded / e.total)
  })
  const vrm = gltf.userData.vrm as VRM | undefined
  if (!vrm) throw new Error(`${url} is not a VRM file`)

  VRMUtils.removeUnnecessaryVertices(gltf.scene)
  VRMUtils.combineSkeletons(gltf.scene)
  VRMUtils.rotateVRM0(vrm)                 // VRM 0.x faces -Z; make it face +Z like VRM 1.0

  // VRM 1.0 faces +Z = towards our camera. Disable frustum culling (skinned meshes can vanish).
  vrm.scene.traverse((o) => { o.frustumCulled = false })
  return vrm
}

/** Humanoid bones the clips may drive; used by the avatar test page to check the rig. */
export const REQUIRED_BONES = [
  'hips', 'spine', 'chest', 'upperChest', 'neck', 'head',
  'leftUpperArm', 'leftLowerArm', 'leftHand', 'rightUpperArm', 'rightLowerArm', 'rightHand',
  ...['left', 'right'].flatMap((s) => [
    'ThumbMetacarpal', 'ThumbProximal', 'ThumbDistal',
    ...['Index', 'Middle', 'Ring', 'Little'].flatMap((f) => ['Proximal', 'Intermediate', 'Distal'].map((j) => f + j)),
  ].map((b) => s + b)),
] as const
