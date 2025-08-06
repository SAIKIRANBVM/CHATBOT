#!/usr/bin/env python3
"""
Comprehensive Production Readiness Test for BEST-E Chatbot
Tests all critical systems: Backend API, Frontend connectivity, Session management, Document processing, Query handling
"""

import requests
import json
import time
import sys
from typing import Dict, Any, List

class ProductionTester:
    def __init__(self):
        self.backend_url = "http://localhost:8000"
        self.frontend_url = "http://localhost:3000"
        self.session_id = None
        self.tab_id = None
        self.test_results = {
            "connectivity": {},
            "session_management": {},
            "document_upload": {},
            "query_processing": {},
            "redis_integration": {},
            "overall_score": 0
        }
    
    def log_test(self, category: str, test_name: str, success: bool, details: str = ""):
        """Log test results"""
        icon = "✅" if success else "❌"
        print(f"  {icon} {test_name}: {details}")
        
        if category not in self.test_results:
            self.test_results[category] = {}
        self.test_results[category][test_name] = {
            "success": success,
            "details": details
        }
    
    def test_connectivity(self) -> bool:
        """Test basic connectivity to both services"""
        print("🔗 Testing Service Connectivity...")
        
        # Test Backend
        try:
            response = requests.get(f"{self.backend_url}/health", timeout=10)
            if response.status_code == 200:
                health_data = response.json()
                self.log_test("connectivity", "Backend Health", True, 
                             f"All services healthy: {list(health_data['services'].keys())}")
                
                # Check individual services
                for service, status in health_data['services'].items():
                    is_healthy = status['status'] == 'healthy'
                    self.log_test("connectivity", f"{service.title()} Service", is_healthy, status['description'])
            else:
                self.log_test("connectivity", "Backend Health", False, f"HTTP {response.status_code}")
                return False
        except Exception as e:
            self.log_test("connectivity", "Backend Health", False, str(e))
            return False
        
        # Test Frontend
        try:
            response = requests.get(self.frontend_url, timeout=10)
            success = response.status_code == 200
            self.log_test("connectivity", "Frontend Access", success, 
                         f"HTTP {response.status_code}" if success else "Failed to connect")
        except Exception as e:
            self.log_test("connectivity", "Frontend Access", False, str(e))
        
        return True
    
    def test_session_management(self) -> bool:
        """Test session creation and management"""
        print("\n👤 Testing Session Management...")
        
        try:
            # Create new session
            response = requests.post(
                f"{self.backend_url}/session/new",
                json={"user_name": "TestUser", "domain": "default"},
                timeout=10
            )
            
            if response.status_code == 200:
                session_data = response.json()
                self.session_id = session_data['session_id']
                self.tab_id = session_data['tab_id']
                self.log_test("session_management", "Session Creation", True, 
                             f"Session: {self.session_id[:12]}..., Tab: {self.tab_id[:12]}...")
                
                # Test session stats
                stats_response = requests.get(
                    f"{self.backend_url}/session/{self.session_id}/stats",
                    timeout=10
                )
                if stats_response.status_code == 200:
                    stats = stats_response.json()
                    self.log_test("session_management", "Session Stats", True, 
                                 f"Tabs: {stats['tabs_count']}, Messages: {stats['total_messages']}")
                else:
                    self.log_test("session_management", "Session Stats", False, f"HTTP {stats_response.status_code}")
                
                return True
            else:
                self.log_test("session_management", "Session Creation", False, f"HTTP {response.status_code}")
                return False
        except Exception as e:
            self.log_test("session_management", "Session Creation", False, str(e))
            return False
    
    def test_document_upload(self) -> bool:
        """Test document upload and processing"""
        print("\n📄 Testing Document Processing...")
        
        if not self.session_id or not self.tab_id:
            self.log_test("document_upload", "Document Upload", False, "No active session")
            return False
        
        try:
            # Create a test document
            test_content = """
            AIP (Absence Intervention Plan) is a comprehensive approach to reducing student absenteeism.
            
            The plan includes four tiers:
            1. Tier 1: Whole-school prevention for 80% of students
            2. Tier 2: Individualized support for 50% of students 
            3. Tier 3: Early intervention for 10-20% of students
            4. Tier 4: Intensive support for 20% of students with severe attendance issues
            
            Each tier uses specific strategies tailored to the level of absenteeism.
            """
            
            files = {
                'files': ('test_aip_document.txt', test_content, 'text/plain')
            }
            
            response = requests.post(
                f"{self.backend_url}/upload?session_id={self.session_id}&tab_id={self.tab_id}",
                files=files,
                timeout=30
            )
            
            if response.status_code == 200:
                upload_data = response.json()
                self.log_test("document_upload", "Document Upload", True, 
                             f"Processed {upload_data['files_processed']} files, {upload_data['chunks_created']} chunks")
                self.log_test("document_upload", "Hybrid Retriever", upload_data['hybrid_retriever_built'], 
                             "Search index built" if upload_data['hybrid_retriever_built'] else "Failed to build search index")
                return upload_data['hybrid_retriever_built']
            else:
                self.log_test("document_upload", "Document Upload", False, f"HTTP {response.status_code}")
                return False
        except Exception as e:
            self.log_test("document_upload", "Document Upload", False, str(e))
            return False
    
    def test_query_processing(self) -> bool:
        """Test query processing and retrieval"""
        print("\n🔍 Testing Query Processing...")
        
        if not self.session_id or not self.tab_id:
            self.log_test("query_processing", "Query Processing", False, "No active session")
            return False
        
        test_queries = [
            ("What is AIP?", "Basic retrieval"),
            ("Explain the different tiers", "Multi-tier retrieval"),
            ("Tell me about tier 2", "Specific reference"),
            ("explain the second one", "Follow-up question")
        ]
        
        all_passed = True
        
        for query, description in test_queries:
            try:
                response = requests.post(
                    f"{self.backend_url}/query?session_id={self.session_id}&tab_id={self.tab_id}",
                    json={
                        "query": query,
                        "top_k": 5,
                        "rerank_top_k": 3,
                        "enable_debug": True
                    },
                    timeout=30
                )
                
                if response.status_code == 200:
                    query_data = response.json()
                    success = query_data['success'] and query_data['sources_count'] > 0
                    details = f"Sources: {query_data['sources_count']}, Confidence: {query_data['confidence']}%, Time: {query_data['processing_time']:.2f}s"
                    self.log_test("query_processing", f"{description} Query", success, details)
                    if not success:
                        all_passed = False
                else:
                    self.log_test("query_processing", f"{description} Query", False, f"HTTP {response.status_code}")
                    all_passed = False
                
                # Small delay between queries
                time.sleep(1)
                
            except Exception as e:
                self.log_test("query_processing", f"{description} Query", False, str(e))
                all_passed = False
        
        return all_passed
    
    def test_redis_integration(self) -> bool:
        """Test Redis session persistence and chat history"""
        print("\n💾 Testing Redis Integration...")
        
        if not self.session_id or not self.tab_id:
            self.log_test("redis_integration", "Redis Integration", False, "No active session")
            return False
        
        try:
            # Get tab messages to test chat history persistence
            response = requests.get(
                f"{self.backend_url}/session/{self.session_id}/tab/{self.tab_id}/messages",
                timeout=10
            )
            
            if response.status_code == 200:
                messages = response.json()
                message_count = len(messages)
                self.log_test("redis_integration", "Chat History Persistence", message_count > 0, 
                             f"{message_count} messages stored")
                
                # Test session stats again to verify persistence
                stats_response = requests.get(
                    f"{self.backend_url}/session/{self.session_id}/stats",
                    timeout=10
                )
                if stats_response.status_code == 200:
                    stats = stats_response.json()
                    self.log_test("redis_integration", "Session State Persistence", True, 
                                 f"Messages: {stats['total_messages']}, Docs: {stats['documents_count']}")
                    return True
                else:
                    self.log_test("redis_integration", "Session State Persistence", False, "Failed to get stats")
                    return False
            else:
                self.log_test("redis_integration", "Chat History Persistence", False, f"HTTP {response.status_code}")
                return False
        except Exception as e:
            self.log_test("redis_integration", "Redis Integration", False, str(e))
            return False
    
    def calculate_overall_score(self) -> int:
        """Calculate overall production readiness score"""
        total_tests = 0
        passed_tests = 0
        
        for category, tests in self.test_results.items():
            if category == "overall_score":
                continue
            for test_name, result in tests.items():
                total_tests += 1
                if result["success"]:
                    passed_tests += 1
        
        score = int((passed_tests / total_tests) * 100) if total_tests > 0 else 0
        self.test_results["overall_score"] = score
        return score
    
    def generate_report(self):
        """Generate final production readiness report"""
        score = self.calculate_overall_score()
        
        print("\n" + "="*60)
        print("🎯 PRODUCTION READINESS REPORT")
        print("="*60)
        
        # Score interpretation
        if score >= 90:
            status = "🟢 READY FOR PRODUCTION"
            recommendation = "All systems operational. Ready for deployment!"
        elif score >= 75:
            status = "🟡 MOSTLY READY"
            recommendation = "Minor issues detected. Review and fix before production."
        elif score >= 50:
            status = "🟠 NEEDS ATTENTION"
            recommendation = "Several issues found. Significant fixes required before production."
        else:
            status = "🔴 NOT READY"
            recommendation = "Critical issues detected. Do not deploy to production."
        
        print(f"Overall Score: {score}%")
        print(f"Status: {status}")
        print(f"Recommendation: {recommendation}")
        print()
        
        # Detailed breakdown
        for category, tests in self.test_results.items():
            if category == "overall_score":
                continue
            
            passed = sum(1 for test in tests.values() if test["success"])
            total = len(tests)
            category_score = int((passed / total) * 100) if total > 0 else 0
            
            print(f"{category.replace('_', ' ').title()}: {passed}/{total} ({category_score}%)")
        
        print("\n" + "="*60)
        
        # Save detailed report
        with open("production_readiness_report.json", "w") as f:
            json.dump(self.test_results, f, indent=2)
        print("📄 Detailed report saved to: production_readiness_report.json")
    
    def run_all_tests(self):
        """Run all production readiness tests"""
        print("🚀 Starting Production Readiness Tests for BEST-E Chatbot")
        print("="*60)
        
        # Run tests in sequence
        connectivity_ok = self.test_connectivity()
        if not connectivity_ok:
            print("\n❌ Critical: Backend connectivity failed. Cannot continue tests.")
            self.generate_report()
            return False
        
        session_ok = self.test_session_management()
        upload_ok = self.test_document_upload() if session_ok else False
        query_ok = self.test_query_processing() if upload_ok else False
        redis_ok = self.test_redis_integration() if session_ok else False
        
        # Generate final report
        self.generate_report()
        
        return self.test_results["overall_score"] >= 75

def main():
    """Main test runner"""
    tester = ProductionTester()
    
    try:
        success = tester.run_all_tests()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️ Tests interrupted by user")
        sys.exit(2)
    except Exception as e:
        print(f"\n\n💥 Test runner failed: {e}")
        sys.exit(3)

if __name__ == "__main__":
    main() 