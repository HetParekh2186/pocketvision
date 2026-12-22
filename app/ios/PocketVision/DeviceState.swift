import Foundation
import UIKit

/// Thermal, memory and battery readings recorded with every benchmark frame.
enum DeviceState {
    /// ProcessInfo.ThermalState: 0 nominal, 1 fair, 2 serious, 3 critical.
    static func thermal() -> Int { ProcessInfo.processInfo.thermalState.rawValue }

    /// Physical memory footprint of the app (what Xcode's memory gauge shows), MB.
    static func footprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1e6 : 0
    }

    static func batteryPct() -> Int {
        let level = UIDevice.current.batteryLevel
        return level < 0 ? -1 : Int(level * 100)
    }

    static var model: String {
        var sys = utsname()
        uname(&sys)
        return withUnsafeBytes(of: &sys.machine) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
    }
}
