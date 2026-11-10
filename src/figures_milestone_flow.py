"""Milestone versions of the flow figures: five-class XGBoost patient+hospital, medical transfer, seed 230."""
from .build_cohort import ROOT
from .figures_flow import load, sankey, icon_array, steps

DEST5 = {4: ('Medical transfer', '#C0392B'), 3: ('Psychiatric transfer', '#E8A0B4'), 1: ('Critical care', '#2E5EAA'),
         2: ('Other inpatient', '#7B4FB3'), 0: ('Discharged home', '#9AA5B1')}


def main():
    data = load(path=ROOT / 'data/rigor_v1/xgb_patient_hospital.npz', target=4)
    y, alert, _, k = data
    hit = int((alert & (y == 4)).sum())
    sankey(data, DEST5, 4, 'Medical-transfer alert', 'Medical transfer', 'medical transfers',
           'Patient flow, validation 2021: triage → medical-transfer alert (XGBoost, top 5%) → actual destination',
           'milestone_sankey.png')
    icon_array(data, 4, 'medical transfers', 'medical transfer', 'milestone_per_1000.png')
    items = [('01', 'Patient arrives', 'Triage records vitals,\ntriage level, reasons,\narrival, history'),
             ('02', 'Hospital context', '13 facility items:\nmetro status, residency,\nboarding, diversion'),
             ('03', 'Model scores', 'Five classes incl.\npsychiatric vs medical\ntransfer'),
             ('04', 'Decision rule', 'Argmax: rare classes\nalmost never win\n(MLP recall 0%)'),
             ('05', 'Rank by risk', 'Sort visits by\nP(medical transfer)\ninstead of argmax'),
             ('06', 'Alert budget', f'Flag the top 5%\n= {k} of {len(y):,} visits\nper validation year'),
             ('07', 'Coordinator', f'Starts transfer prep;\n{hit} of {k} alerts are\nreal medical transfers'),
             ('08', 'Evaluate', 'Unseen-hospital CV,\ncluster bootstrap,\nsurvey weights')]
    steps(items, 'From triage to a medical-transfer alert: the alert-budget pipeline', 'milestone_steps.png')


if __name__ == '__main__':
    main()
