import Johnson.PVR.Program

@[export pv_cons]
def pvCons (h : String) (t : List String) : List String := h :: t

@[export pv_standalone_main]
def pvStandaloneMain (args : List String) : IO UInt32 := PV.Program.run args
