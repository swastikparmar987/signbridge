/** Maps getUserMedia failures to a short, actionable message for the camera panel. */

export interface CameraErrorState {
  code: "permission-denied" | "not-found" | "device-busy" | "unsupported" | "unknown"
  message: string
}

export const UNSUPPORTED_CAMERA_ERROR: CameraErrorState = {
  code: "unsupported",
  message: "Camera access requires a supported browser on localhost or HTTPS."
}

export function toCameraError(err: unknown): CameraErrorState {
  const errObj = err as { name?: string; message?: string } | null
  const name = errObj?.name || ""
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return {
      code: "permission-denied",
      message: "Camera permission is blocked. Enable webcam access in browser settings and retry."
    }
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return { code: "not-found", message: "No webcam device detected on this machine." }
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return { code: "device-busy", message: "Camera is currently in use by another application." }
  }
  return { code: "unknown", message: errObj?.message || "Unable to start webcam stream." }
}
