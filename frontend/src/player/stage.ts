import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import type { VRM } from '@pixiv/three-vrm'

/** Renderer + camera + lights + render loop. Framework-free (reused on mobile). */
export class Stage {
  readonly renderer: THREE.WebGLRenderer
  readonly scene = new THREE.Scene()
  readonly camera: THREE.PerspectiveCamera
  readonly controls: OrbitControls
  private clock = new THREE.Clock()
  private vrm: VRM | null = null
  private listeners: ((dt: number) => void)[] = []
  private raf = 0
  private resizeObs: ResizeObserver

  constructor(private container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    container.appendChild(this.renderer.domElement)

    this.scene.background = new THREE.Color(0xeef1f5)
    this.camera = new THREE.PerspectiveCamera(28, 1, 0.1, 20)
    this.camera.position.set(0, 1.3, 2.5)        // framed on the signing space (head to waist)
    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.target.set(0, 1.25, 0)
    this.controls.update()

    const key = new THREE.DirectionalLight(0xffffff, 2.2)
    key.position.set(1, 2, 2)
    this.scene.add(key, new THREE.AmbientLight(0xffffff, 0.9))

    this.resizeObs = new ResizeObserver(() => this.resize())
    this.resizeObs.observe(container)
    this.resize()
    this.loop()
  }

  setAvatar(vrm: VRM) {
    if (this.vrm) this.scene.remove(this.vrm.scene)
    this.vrm = vrm
    this.scene.add(vrm.scene)
  }

  /** called every frame with delta time (s), before the avatar is updated and drawn */
  onFrame(fn: (dt: number) => void) {
    this.listeners.push(fn)
    return () => { this.listeners = this.listeners.filter((f) => f !== fn) }
  }

  private resize() {
    const w = this.container.clientWidth || 1
    const h = this.container.clientHeight || 1
    this.renderer.setSize(w, h)
    this.camera.aspect = w / h
    this.camera.updateProjectionMatrix()
  }

  private loop = () => {
    this.raf = requestAnimationFrame(this.loop)
    const dt = Math.min(this.clock.getDelta(), 0.1)
    for (const fn of this.listeners) fn(dt)
    this.vrm?.update(dt)        // copies normalized bones -> real bones, updates expressions/spring bones
    this.renderer.render(this.scene, this.camera)
  }

  dispose() {
    cancelAnimationFrame(this.raf)
    this.resizeObs.disconnect()
    this.controls.dispose()
    this.renderer.dispose()
    this.renderer.domElement.remove()
  }
}
