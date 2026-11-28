# Legislation, company and governance assumptions

The brief puts us with the **International Space Organisation (ISO), New York City, 2199**.
Technology is not enough: almost every lever in our solution needs a legal hook. Examples are
permission to touch someone else's dead satellite, an obligation to share orbit data, and money
to pay for removal. This document lists what we assume exists in 2199, what we propose ISO
enacts, and what we assume about the ~250 operators in `satellites.csv`.

> **Note for the pitch:** today's real-world rules are given as the *seed* of each 2199
> assumption. This makes the proposal credible: we extend existing law rather than inventing it.

---

## 1. Legal foundation we assume still applies in 2199

| Today's instrument | What it says (simplified) | Our 2199 assumption |
|---|---|---|
| **Outer Space Treaty (1967), Art. VI** | States are responsible for national space activities, including private companies, and must authorise and supervise them. | Still the basis. Every operator in the CSV has a "responsible state" that licenses it. |
| **Outer Space Treaty, Art. VIII** | The state of registry keeps jurisdiction and control over its objects, **even when dead**. Ownership does not lapse. | This is the biggest legal barrier to debris removal: you cannot legally grab another operator's dead satellite. We assume it still holds, so ISO needs a consent/abandonment mechanism (§3.3). |
| **Outer Space Treaty, Art. IX** | "Due regard" for others; consult before potentially harmful activities. | Basis for mandatory conjunction-data sharing and manoeuvre coordination. |
| **Liability Convention (1972)** | Absolute liability for damage on Earth; **fault-based** liability for damage in space. | Proving fault for a debris strike is nearly impossible today. ISO adds a presumption of fault for non-compliant objects (§3.5). |
| **Registration Convention (1975)** | Objects launched must be registered. | ISO catalogue IDs (`SAT-xxxxxx`) are the 2199 registry. |
| **IADC Debris Mitigation Guidelines** | 25-year post-mission LEO disposal; GEO re-orbit at least 235 km + 1000·Cr·A/m above GEO. | Our GEO "graveyard belt" (36,000-37,000 km in the CSV) follows this rule. |
| **ISO 24113 (space debris mitigation standard)** / **UN COPUOS Long-Term Sustainability Guidelines (2019)** | Technical mitigation requirements; voluntary best practice. | In 2199, ISO (the organisation) turns these into binding licence conditions. |
| **FCC 5-year rule (US, 2022)**, **ESA Zero Debris approach** | Shorter LEO disposal deadline; aim for zero new debris. | Our proposed Act adopts a **5-year LEO disposal rule** (§3.1). |

## 2. Institutional assumptions

1. **ISO has binding authority** over orbital traffic, like ICAO for aviation, ITU for spectrum and
   the IMO for shipping. National regulators license operators; ISO sets the global rules,
   runs the catalogue and the coordination hub, and can sanction operators through their licensing state.
2. **ISO operates the Orbital Traffic Coordination Hub** in New York: a 24/7 conjunction screening
   service (our PyTorch engine is the prototype) that sends warnings and arbitrates manoeuvres.
3. **Funding** comes from an Orbital Use Fee (§3.4), not from taxpayers of a few nations.
4. **Dispute resolution** goes through an ISO Orbital Tribunal, with binding arbitration written into every licence.

## 3. Proposed: "ISO Orbital Stewardship Act (2200)"

### 3.1 Prevention (stop making new debris)
- **5-year disposal rule in LEO**; GEO boost to the graveyard belt within 1 year of end of mission.
  The model shows this lever alone saves ~10,400 satellites over 25 years: the single biggest lever.
- **Disposal-reliability requirement:** a satellite must have ≥ 90% probability of successful disposal
  (spare fuel reserved, passivation, a docking/grapple fixture for ADR).
- **Design-for-removal standard:** all new satellites carry a standard docking plate and retro-reflectors,
  so a tug can capture them cheaply if they die.
- **Ban on deliberate fragmentation**, including destructive anti-satellite tests and debris "solutions"
  that break objects apart. Breaking one creates more debris (from the brief).

### 3.2 Transparency (make collision avoidance work)
- **Mandatory ephemeris and covariance sharing** with the ISO hub, at least daily and after every manoeuvre.
- **Manoeuvre notification** at least 4 h before execution (prevents two satellites dodging into each other).
- **Tracking-data commons:** sensor-network operators sell data to ISO at regulated prices; ISO publishes the catalogue openly.
- **Right of way:** a manoeuvrable satellite gives way to a non-manoeuvrable one. Between two manoeuvrable
  satellites, the one with the lower operational cost of manoeuvring moves (ISO arbitrates); crewed vehicles never move for uncrewed ones.

### 3.3 Removal (legal permission to clean up)
- **Abandonment doctrine:** a dead object whose operator does not dispose of it within the deadline, or
  does not answer an ISO removal notice within 90 days, is declared *abandoned*. Jurisdiction is
  transferred to ISO for the purpose of removal only. This solves the Art. VIII consent problem.
- **Licensed ADR contractors:** only certified operators may capture objects; capture must keep the
  object whole (no harpoons that shed pieces, no explosives).
- **Removal priority list:** published by ISO using the criticality index from our model
  (collision rate × fragments released × debris lifetime × active satellites nearby). The 352-tonne dead station SAT-395907 is #1.
- **Security safeguard:** dual-use concern (a tug can also disable satellites) is handled by ISO observers
  on every ADR mission, published trajectories, and no ADR against active satellites.

### 3.4 Money (who pays)
- **Orbital Use Fee:** annual fee per active satellite, scaled by the collision risk it imposes
  (orbit density × cross-section × lifetime). Economists have proposed this for today's congestion problem.
- **Removal deposit bond:** paid at launch and refunded when the satellite is disposed of on time.
  If it dies and is abandoned, the bond funds its removal.
- **Polluter pays for legacy debris:** operators of existing dead objects receive an invoice for
  removal at cost. Old or defunct operators' objects are paid from the fee fund.
- **Shield-kit subsidy:** ISO co-funds in-orbit shield upgrades for public-good satellites (weather,
  navigation, disaster response) and for operators from lower-income states.

### 3.5 Liability and insurance
- **Presumption of fault:** if a collision involves an object that broke disposal or data-sharing rules,
  that object's operator is presumed at fault.
- **Mandatory third-party liability insurance**, priced on the satellite's modelled risk. This makes the
  Orbital Use Fee and good behaviour pay off privately.
- **ADR contractor liability:** if a capture creates debris, the contractor is liable (strict liability),
  which makes contractors capture objects whole.

## 4. Company assumptions (the ~250 operators in the CSV)

| # | Assumption | Implication for our solution |
|---|---|---|
| C-1 | Operators are a mix of national agencies ("… Space Agency"), defence ("… Defense"), and commercial companies ("… Aerospace", "… Spacelines"). | Defence operators may refuse to share precise ephemerides, so the sensor network must track them independently. |
| C-2 | Operators act in their own interest: they comply when it is cheaper than not complying. | Hence bonds, fees and insurance rather than voluntary guidelines (baseline compliance is only 55%). |
| C-3 | 80% of active satellites can manoeuvre; most cubesats and older satellites cannot. | Non-manoeuvrable satellites rely on shields and on others moving out of their way. |
| C-4 | Operators accept in-orbit servicing (shield kits, refuelling) if the cost is below the value of the satellite's remaining life. | Fit shields to the most-exposed satellites first (that is what the model does). |
| C-5 | Defunct companies exist (launch years back to 2030). | Their objects fall under the abandonment doctrine and the legacy fund. |
| C-6 | Debris has no owner in practice but is attributable to a parent operator (`origin`). | Polluter-pays invoices can be addressed using the CSV `origin` field. |
| C-7 | Insurers price risk using shared data. | Our risk model doubles as an insurance pricing tool, which is a business model for the hub. |

## 5. People and future (judging criterion from the brief)

- **Fairness:** fees scale with the risk imposed, so small operators and lower-income states with few,
  low-risk satellites pay little. A discount applies to public-good missions.
- **Community direction:** ISO governance gives every licensing state a seat. Operators, insurers,
  astronomers and the public (who rely on weather, navigation and communications) sit on the removal-priority advisory board.
- **Fair labour:** ADR, servicing and sensor operations create skilled jobs. Contracts require training
  programmes in member states, not only the established space powers.
- **Long term (10+ years):** the Future tab shows the effect growing with time: 64% fewer satellite losses
  over 25 years, and a debris population 2.5× smaller in year 25. Prevention laws keep paying off long after the hardware has retired.

## 6. Open questions the team should decide (and say in the pitch)

1. Is ISO a treaty organisation with enforcement power, or a coordinating body? (We assume enforcement through licensing states.)
2. How high should the Orbital Use Fee be? (Set it to fund N removals per year plus the sensor network; see the ADR slider.)
3. Should defence satellites be exempt from data sharing? (Our answer: no exemption, but encrypted precise data, with only covariance shared.)
4. Who owns the material recovered from removed objects (in-orbit recycling)? (Suggest: ISO, sold to fund the scheme.)
5. What happens if an ADR capture fails and creates debris? (Strict contractor liability plus insurance.)
