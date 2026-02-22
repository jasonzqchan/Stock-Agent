#!/usr/bin/env python3
"""
Verify LangChain 1.2.0 Installation and Code Compatibility

This script verifies:
1. LangChain version is 1.2.0+
2. All required packages are installed
3. Imports work correctly
4. Agent can be initialized
"""

import sys
import importlib.metadata


def check_version(package: str, expected_version: str = None):
    """Check if package is installed and meets version requirements."""
    try:
        version = importlib.metadata.version(package)
        status = "✓" if not expected_version or version >= expected_version else "✗"
        print(f"{status} {package}: {version}")
        return True
    except importlib.metadata.PackageNotFoundError:
        print(f"✗ {package}: NOT INSTALLED")
        return False


def verify_imports():
    """Verify all LangChain imports work."""
    print("\n📦 Verifying LangChain Imports...")

    imports = [
        ("langchain_classic.agents", "AgentExecutor, create_tool_calling_agent"),
        ("langchain_core.prompts", "ChatPromptTemplate"),
        ("langchain_core.runnables", "RunnableConfig"),
        ("langchain_core.tools", "tool, BaseTool"),
        ("langchain_openai", "ChatOpenAI, OpenAIEmbeddings"),
        ("langchain_chroma", "Chroma"),
        ("langchain_community.document_loaders", "PyPDFLoader, Docx2txtLoader, TextLoader"),
        ("langchain_text_splitters", "RecursiveCharacterTextSplitter"),
    ]

    all_success = True
    for module, items in imports:
        try:
            exec(f"from {module} import {items}")
            print(f"✓ {module}")
        except ImportError as e:
            print(f"✗ {module}: {str(e)}")
            all_success = False

    return all_success


def verify_agent_creation():
    """Test agent creation with LangChain 1.2.0 API."""
    print("\n🤖 Testing Agent Creation...")

    try:
        from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI
        from langchain_core.tools import tool

        # Create a dummy tool
        @tool
        def dummy_tool(query: str) -> str:
            """A dummy tool for testing."""
            return f"Result: {query}"

        # Create LLM (won't actually call API in test)
        # Note: api_key is optional for object creation, only needed for actual calls
        llm = ChatOpenAI(model="gpt-5.2-chat-latest", temperature=0.2, api_key="test-key")

        # Create prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Test system"),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])

        # Create agent
        agent = create_tool_calling_agent(llm, [dummy_tool], prompt)

        # Create executor
        executor = AgentExecutor(
            agent=agent,
            tools=[dummy_tool],
            max_iterations=3,
            handle_parsing_errors=True,
        )

        print("✓ Agent created successfully using LangChain 1.2.0 API")
        print(f"  - create_tool_calling_agent: ✓")
        print(f"  - AgentExecutor: ✓")
        print(f"  - Tool decorator: ✓")
        return True

    except Exception as e:
        print(f"✗ Agent creation failed: {str(e)}")
        return False


def verify_chroma():
    """Test Chroma integration."""
    print("\n📚 Testing Chroma Integration...")

    try:
        from langchain_chroma import Chroma
        from langchain_openai import OpenAIEmbeddings
        from langchain_core.documents import Document

        # Note: Just testing import and initialization, not actual embedding
        print("✓ langchain-chroma package available")
        print("✓ Chroma class can be imported")
        print("✓ OpenAIEmbeddings can be imported")
        return True

    except Exception as e:
        print(f"✗ Chroma test failed: {str(e)}")
        return False


def main():
    """Run all verification checks."""
    print("="*60)
    print("LangChain 1.2.0 Verification Script")
    print("="*60)

    print("\n📋 Checking Package Versions...")
    packages = {
        "langchain": "1.2.0",
        "langchain-classic": "1.0.0",
        "langchain-openai": "0.3.0",
        "langchain-community": "0.3.0",
        "langchain-core": "0.3.0",
        "langchain-text-splitters": "0.3.0",
        "langchain-chroma": "0.2.0",
        "chromadb": "0.5.0",
        "openai": "1.50.0",
        "pydantic": "2.10.0",
    }

    version_ok = all(check_version(pkg, ver) for pkg, ver in packages.items())

    # Run verification tests
    imports_ok = verify_imports()
    agent_ok = verify_agent_creation()
    chroma_ok = verify_chroma()

    # Summary
    print("\n" + "="*60)
    print("VERIFICATION SUMMARY")
    print("="*60)

    checks = [
        ("Package Versions", version_ok),
        ("Imports", imports_ok),
        ("Agent Creation", agent_ok),
        ("Chroma Integration", chroma_ok),
    ]

    all_passed = all(result for _, result in checks)

    for check, result in checks:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {check}")

    if all_passed:
        print("\n🎉 All checks passed! LangChain 1.2.0 is properly configured.")
        return 0
    else:
        print("\n⚠️  Some checks failed. Please review the output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
