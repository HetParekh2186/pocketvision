package dev.pocketvision.bench

import android.content.Context
import android.os.BatteryManager
import android.os.Debug
import android.os.PowerManager

/** Thermal, memory and battery readings recorded with every benchmark frame. */
class DeviceState(context: Context) {
    private val power = context.getSystemService(PowerManager::class.java)
    private val battery = context.getSystemService(BatteryManager::class.java)
    private val runtime = Runtime.getRuntime()

    /** PowerManager.THERMAL_STATUS_* (0 = none ... 6 = shutdown). */
    fun thermal(): Int = power.currentThermalStatus

    fun javaHeapMb(): Double = (runtime.totalMemory() - runtime.freeMemory()) / 1e6

    fun nativeHeapMb(): Double = Debug.getNativeHeapAllocatedSize() / 1e6

    fun batteryPct(): Int = battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
}
