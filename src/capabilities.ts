import type { SupportStatus } from "./types.js";

interface MinimalGpuAdapter {
  features?: { has(name: string): boolean };
  info?: { vendor?: string; architecture?: string };
}

interface MinimalNavigatorGpu {
  requestAdapter(): Promise<MinimalGpuAdapter | null>;
}

export interface WebGpuCheckOptions {
  /** Allow WebGPU model loading on mobile devices (default `false` due to mobile tab OOM limits). */
  allowMobile?: boolean;
}

/** Conservative heuristic for mobile/tablet browsers where allocating 300-800 MB GPU buffers risks tab OOM. */
export function isMobileDevice(): boolean {
  if (typeof navigator === "undefined") return false;
  const ua = navigator.userAgent || "";
  if (/Android|iPhone|iPad|iPod|Mobile/i.test(ua)) return true;
  // iPadOS Safari reports Macintosh UA with multi-touch support
  if (/Macintosh/i.test(ua) && typeof navigator.maxTouchPoints === "number" && navigator.maxTouchPoints > 1) {
    return true;
  }
  return false;
}

/**
 * Checks whether the current browser environment can actually run WebGPU ONNX inference.
 *
 * Importantly, this awaits `navigator.gpu.requestAdapter()` rather than only checking
 * `"gpu" in navigator` (e.g., default Linux Chrome exposes `navigator.gpu` while returning
 * a `null` adapter unless Vulkan is enabled).
 */
export async function checkWebGpuSupport(options: WebGpuCheckOptions = {}): Promise<SupportStatus> {
  const mobile = isMobileDevice();
  if (mobile && !options.allowMobile) {
    return {
      supported: false,
      reason: "In-browser WebGPU models are disabled by default on mobile devices to avoid tab OOM crashes.",
      details: { gpuAvailable: false, shaderF16: false, mobile: true },
    };
  }

  if (typeof navigator === "undefined") {
    return {
      supported: false,
      reason: "WebGPU requires a browser environment.",
      details: { gpuAvailable: false, shaderF16: false, mobile: false },
    };
  }

  const gpu = (navigator as unknown as { gpu?: MinimalNavigatorGpu }).gpu;
  if (!gpu || typeof gpu.requestAdapter !== "function") {
    return {
      supported: false,
      reason: "WebGPU is not available in this browser or context (requires HTTPS or localhost).",
      details: { gpuAvailable: false, shaderF16: false, mobile },
    };
  }

  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) {
      return {
        supported: false,
        reason: "navigator.gpu is present, but no WebGPU adapter could be acquired.",
        details: { gpuAvailable: false, shaderF16: false, mobile },
      };
    }

    const shaderF16 = Boolean(adapter.features?.has("shader-f16"));
    return {
      supported: true,
      details: {
        gpuAvailable: true,
        shaderF16,
        mobile,
        recommendedDtype: shaderF16 ? "q4f16" : "q4",
        adapterVendor: adapter.info?.vendor,
        adapterArchitecture: adapter.info?.architecture,
      },
    };
  } catch (err) {
    return {
      supported: false,
      reason: `WebGPU adapter check failed: ${err instanceof Error ? err.message : String(err)}`,
      details: { gpuAvailable: false, shaderF16: false, mobile },
    };
  }
}
