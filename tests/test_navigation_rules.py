import unittest
from math import pi
from maritime.core import Vessel
from maritime.navigation_rules import NavigationRules


class NavigationRuleTests(unittest.TestCase):
    def test_clear_water_has_no_penalties_and_allows_stop(self):
        for speed in (0,3):
            terms=NavigationRules().assess(Vessel(0,0,0),[Vessel(1800,1800,0,0)],0,speed)
            self.assertTrue(all(value==0 for value in terms.values()))

    def test_head_on_requires_effective_action_not_just_no_port_turn(self):
        monitor=NavigationRules()
        terms=monitor.assess(Vessel(0,0,0),[Vessel(0,400,pi)],0,3)
        self.assertLess(terms['rule14_starboard'],0)
        self.assertLess(terms['rule13_16_keep_clear'],0)
        self.assertEqual(monitor.last['risk_contacts'],[0])

    def test_stopping_before_static_object_is_not_punished(self):
        own=Vessel(0,0,0);contacts=[Vessel(0,70,0,0)]
        stop=NavigationRules().assess(own,contacts,0,0)
        go=NavigationRules().assess(own,contacts,0,3)
        self.assertEqual(stop['rule8_effective_action'],0)
        self.assertLess(go['rule8_effective_action'],0)

    def test_stand_on_emergency_relaxes_hold_but_checks_avoidance(self):
        terms=NavigationRules().assess(Vessel(0,0,0),[Vessel(-30,30,pi/2)],0,3)
        self.assertEqual(terms['rule17_hold'],0)
        self.assertLess(terms['rule17_emergency_action'],0)

    def test_role_persists_until_past_and_clear(self):
        monitor=NavigationRules();own=Vessel(0,0,0)
        monitor.assess(own,[Vessel(0,70,0,1)],0,3)
        self.assertEqual(monitor.encounters[0][0],'overtaking')
        monitor.assess(own,[Vessel(10,30,pi/2,1)],0,3)
        self.assertEqual(monitor.encounters[0][0],'overtaking')
        monitor.assess(own,[Vessel(0,-100,0,1)],0,3)
        self.assertNotIn(0,monitor.encounters)

    def test_env_and_arbitrary_scenario_monitor(self):
        from maritime.rl.env import NavigationEnv
        from maritime.benchmark import run
        from gymnasium.utils.env_checker import check_env
        check_env(NavigationEnv(reward_version='navigation'),skip_render_check=True)
        r=run('head_on',limit=2,navigation_monitor=True)
        self.assertIn('penalties',r['trace'][0]['navigation_rules'])

    def test_rotation_invariance(self):
        from dataclasses import replace
        from math import sin,cos
        own=Vessel(0,0,0);target=Vessel(0,300,pi)
        angle=1.7
        def rotate(v):
            return replace(v,x=v.x*cos(angle)+v.y*sin(angle),y=-v.x*sin(angle)+v.y*cos(angle),heading=v.heading+angle)
        a=NavigationRules().assess(own,[target],-.3,3)
        b=NavigationRules().assess(rotate(own),[rotate(target)],angle-.3,3)
        self.assertEqual(a,b)

    def test_secondary_contact_and_polygon_are_checked(self):
        own=Vessel(0,0,0);remote=Vessel(1800,1800,0,0)
        monitor=NavigationRules()
        terms=monitor.assess(own,[remote,Vessel(0,300,pi)],0,3)
        self.assertEqual(monitor.last['risk_contacts'],[1])
        self.assertLess(terms['rule14_starboard'],0)
        terms=NavigationRules().assess(own,[remote],0,3,[[[-20,60],[20,60],[20,80],[-20,80]]])
        self.assertLess(terms['rule8_effective_action'],0)
