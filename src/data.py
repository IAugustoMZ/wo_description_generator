equipment_class_codes = {
    "Rotating": [
        ("Blowers and fans", "BL"),
        ("Centrifuges", "CF"),
        ("Combustion engines", "CE"),
        ("Compressors", "CO"),
        ("Electric generators", "EG"),
        ("Electric motors", "EM"),
        ("Gas turbines", "GT"),
        ("Liquid expanders", "LE"),
        ("Mixers", "MI"),
        ("Pumps", "PU"),
        ("Steam turbines", "ST"),
        ("Turboexpanders", "TE"),
    ],
    "Mechanical": [
        ("Conveyors and elevators", "CV"),
        ("Cranes", "CR"),
        ("Filters and strainers", "FS"),
        ("Heat exchangers", "HE"),
        ("Heaters and boilers", "HB"),
        ("Loading arms", "LA"),
        ("Onshore pipelines", "PL"),
        ("Piping", "PI"),
        ("Pressure vessels", "VE"),
        ("Silos", "SI"),
        ("Steam ejectors", "SE"),
        ("Storage tanks", "TA"),
        ("Swivels", "SW"),
        ("Turrets", "TU"),
        ("Winches", "WI"),
    ],
    "Electrical": [
        ("Frequency converters", "FC"),
        ("Power cables and terminations (topside/onshore)", "PC"),
        ("Power transformers", "PT"),
        ("Switchgear", "SG"),
        ("Uninterruptible power supply", "UP"),
    ],
    "Safety and control": [
        ("Control logic units", "CL"),
        ("Emergency communication equipment", "EC"),
        ("Escape, evacuation and rescue", "ER"),
        ("Fire and gas detectors", "FG"),
        ("Fire-fighting equipment", "FF"),
        ("Flare ignition", "FI"),
        ("Inert-gas equipment", "IG"),
        ("Input devices", "IP"),
        ("Lifeboats", "LB"),
        ("Nozzles", "NO"),
        ("Telecommunications", "TC"),
        ("Valves", "VA"),
    ],
    "Subsea": [
        ("Dry tree risers", "DT"),
        ("Risers", "PR"),
        ("Subsea compressors", "SC"),
        ("Subsea diving equipment", "SD"),
        ("Subsea electrical power distribution", "EP"),
        ("Subsea flowlines", "FL"),
        ("Subsea heat exchangers", "SH"),
        ("Subsea intervention", "CI"),
        ("Subsea manifolds", "MA"),
        ("Subsea pipelines", "SL"),
        ("Submarine power cables", "CA"),
        ("Subsea pressure vessels", "SV"),
        ("Subsea production control", "CS"),
        ("Subsea pumps", "SP"),
        ("Subsea templates", "TM"),
        ("Subsea wellhead and X-mas trees", "XT"),
    ],
    "Well completion": [
        ("Downhole safety valves", "SS"),
        ("Downhole well completion", "WE"),
        ("Electrical submersible pumps", "ESP"),
        ("Surface wellhead and X-mas trees", "XD"),
    ],
    "Drilling": [
        ("Cementing equipment", "CG"),
        ("Choke and manifolds", "DC"),
        ("Crown and travelling blocks", "TB"),
        ("Derrick", "DE"),
        ("Diverters", "DI"),
        ("Drawworks", "DW"),
        ("Drilling and completion risers", "DD"),
        ("Drill strings", "DS"),
        ("Mud-treatment equipment", "DM"),
        ("Pipe handling equipment", "DH"),
        ("Riser compensators", "DR"),
        ("String-motion compensators", "MC"),
        ("Subsea blowout preventers (BOP)", "BO"),
        ("Surface blowout preventers (BOP)", "BT"),
        ("Top drives", "TD"),
    ],
    "Well intervention": [
        ("Coiled tubing, surface equipment", "W1"),
        ("Coiled tubing, surface well control equipment", "WC"),
        ("Coiled tubing, work strings", "W2"),
        ("Coiled tubing, bottom-hole assemblies", "W3"),
        ("Snubbing, surface equipment", "W1"),
        ("Snubbing, work strings", "W2"),
        ("Snubbing, surface well control equipment", "WC"),
        ("Snubbing, pipes and bottom hole assemblies", "W3"),
        ("Subsea well intervention", "OI"),
        ("Wireline, surface equipment", "W1"),
        ("Wireline, surface well control equipment", "WC"),
        ("Wireline, slick lines, braided cables and electric cables", "W2"),
        ("Wireline, bottom-hole assemblies", "W3"),
    ],
    "Marine": [
        ("Anchor windlasses and mooring equipment", "AM"),
        ("De-icing equipment", "IC"),
        ("Dynamic positioning equipment", "DP"),
        ("Helicopter deck with equipment", "HT"),
        ("Jacking and fixation", "JF"),
        ("Marine disconnection equipment", "MD"),
        ("Thrusters", "TH"),
        ("Towing equipment", "TO"),
    ],
    "Utilities": [
        ("Air-supply equipment", "AI"),
        ("De-superheaters", "SU"),
        ("Flare ignition equipment", "FE"),
        ("Heating/cooling media", "HC"),
        ("Hydraulic power units", "HP"),
        ("Nitrogen-supply equipment", "NI"),
        ("Open /Close drain equipment", None),
    ]
}

failure_modes = {
    "rotating": {
        "AIR": {
            "description": "Abnormal instrument reading",
            "examples": "False alarm, faulty instrument indication",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "BRD": {
            "description": "Breakdown",
            "examples": "Serious damage (seizure, breakage)",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "ERO": {
            "description": "Erratic output",
            "examples": "Oscillating, hunting, instability",
            "equipment_class_codes": ["CE", "CO", "EM", "GT", "PU", "ST", "TE"]
        },
        "ELF": {
            "description": "External leakage - fuel",
            "examples": "External leakage of supplied fuel/gas",
            "equipment_class_codes": ["CE", "GT", "ST"]
        },
        "ELP": {
            "description": "External leakage - process medium",
            "examples": "Oil, gas, condensate, water",
            "equipment_class_codes": ["CO", "GT", "PU", "ST", "TE"]
        },
        "ELU": {
            "description": "External leakage - utility medium",
            "examples": "Lubricant, cooling water",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "FTS": {
            "description": "Failure to start on demand",
            "examples": "Doesn't start on demand",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "HIO": {
            "description": "High output",
            "examples": "Overspeed/output above acceptance",
            "equipment_class_codes": ["CE", "CO", "EM", "GT", "PU", "ST", "TE"]
        },
        "INL": {
            "description": "Internal leakage",
            "examples": "Leakage internally of process or utility fluids",
            "equipment_class_codes": ["CE", "CO", "GT", "PU", "ST", "TE"]
        },
        "LOO": {
            "description": "Low output",
            "examples": "Delivery/output below acceptance",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "NOI": {
            "description": "Noise",
            "examples": "Abnormal noise",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "OHE": {
            "description": "Overheating",
            "examples": "Machine parts, exhaust, cooling water",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "PDE": {
            "description": "Parameter deviation",
            "examples": "Monitored parameter exceeding limits, e.g. high/low alarm",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "PLU": {
            "description": "Plugged/ choked",
            "examples": "Flow restriction(s)",
            "equipment_class_codes": ["CE", "CO", "GT", "PU", "ST", "TE"]
        },
        "SER": {
            "description": "Minor in-service problem",
            "examples": "Loose items, discoloration, dirt problem",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "STD": {
            "description": "Structural deficiency",
            "examples": "Material damages (cracks, wear, fracture, corrosion)",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "STP": {
            "description": "Failure to stop on demand",
            "examples": "Doesn't stop on demand",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "OTH": {
            "description": "Other",
            "examples": "Failure modes not covered above",
            "equipment_class_codes": ["CE", "CO", "EG", "EM"]
        },
        "UNK": {
            "description": "Unknown",
            "examples": "Too little information to define a failure mode",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "UST": {
            "description": "Spurious stop",
            "examples": "Unexpected shutdown",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        },
        "VIB": {
            "description": "Vibration",
            "examples": "Abnormal vibration",
            "equipment_class_codes": ["CE", "CO", "EG", "EM", "GT", "PU", "ST", "TE"]
        }
    }
}

failure_mode_options = {
    "BRD": "Breakdown",
    "FTI": "Failure to function as intended",
    "OTH": "Other",
    "SER": "Minor in-service problems",
    "STD": "Structural deficiency",
    "CSF": "Control / Signal failure",
    "ERO": "Erratic output",
    "FTF": "Failure to function on demand",
    "NOI": "Noise",
    "PLU": "Plugged / Choked",
    "IHT": "Insufficient heat transfer",
    "AIR": "Abnormal instrument reading",
    "PDE": "Parameter deviation",
    "ELU": "External leakage - utility medium",
    "UNK": "Unknown",
    "ELP": "External leakage - process medium",
    "HIO": "High output",
    "LOO": "Low output",
    "NOO": "No output",
    "SPO": "Spurious operation",
    "PTF": "Power/signal transmission failure",
    "FTC": "Failure to close on demand",
    "FTO": "Failure to open on demand",
    "OHE": "Overheating",
    "DOP": "Delayed operation",
    "INL": "Internal leakage",
    "LCP": "Leakage in closed position",
    "FOV": "Faulty output voltage",
    "UST": "Spurious stop",
    "POW": "Insufficient power",
    "VIB": "Vibration",
    "FTS": "Failure to start on demand",
    "LOA": "Load drop",
    "SLP": "Slippage",
    "ELF": "External leakage - fuel",
    "FRO": "Failure to rotate",
    "STP": "Failure to stop on demand",
    "HTF": "Heating failure",
    "FWR": "Failure while running",
    "FCO": "Failure to connect",
    "FTD": "Failure to disconnect",
    "FTL": "Failure to lock/unlock",
    "STU": "Stuck",
    "SBU": "Sludge build-up",
    "LOB": "Loss of buoyancy",
    "MOF": "Mooring failure",
    "LBP": "Low oil supply pressure",
}