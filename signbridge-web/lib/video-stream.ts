/**
 * Keeps a camera stream attached to whichever <video> element is currently mounted.
 *
 * Views can swap their <video> element (wizard steps, tabs, conditional rendering) while the
 * camera keeps running. Without re-attaching, the new element stays black even though the
 * camera light is on. Call this from the frame loop: it is a no-op once the element is wired.
 */
export function ensureVideoStream(
  video: HTMLVideoElement | null | undefined,
  stream: MediaStream | null | undefined
): boolean {
  if (!video || !stream) return false
  if (video.srcObject !== stream) {
    video.muted = true
    video.playsInline = true
    video.srcObject = stream
    void video.play().catch(() => {})
  } else if (video.paused && video.readyState >= 2) {
    void video.play().catch(() => {})
  }
  return true
}
