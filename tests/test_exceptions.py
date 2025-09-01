"""
Test exception handling.
"""

from src.peche.exceptions import (
    ConfigurationError,
    DependencyError,
    ErrorContext,
    ErrorSummary,
    LLMError,
    PecheError,
    RowError,
    StepExecutionError,
    TemplateError,
    ValidationError,
    create_error_context,
)


def test_error_context():
    """Test ErrorContext creation."""
    context = ErrorContext(
        step_name="TestStep",
        step_index=0,
        row_index=1,
        row_data={"id": 1, "text": "test"},
    )

    assert context.step_name == "TestStep"
    assert context.step_index == 0
    assert context.row_index == 1
    assert context.row_data == {"id": 1, "text": "test"}


def test_create_error_context():
    """Test create_error_context helper."""
    context = create_error_context(
        step_name="TestStep", step_index=0, custom_info="test"
    )

    assert context.step_name == "TestStep"
    assert context.additional_info == {"custom_info": "test"}


def test_peche_exception():
    """Test base PecheError."""
    context = ErrorContext(step_name="TestStep", step_index=0)
    exc = PecheError("Test error", context)

    assert "TestStep" in str(exc)
    assert "Test error" in str(exc)
    assert exc.is_resumable

    resume_info = exc.resume_info
    assert resume_info["step_name"] == "TestStep"
    assert resume_info["error_type"] == "PecheError"


def test_step_execution_error():
    """Test StepExecutionError."""
    context = ErrorContext(step_name="TestStep", step_index=0)
    exc = StepExecutionError("Execution failed", context)

    assert isinstance(exc, PecheError)
    assert "Execution failed" in str(exc)


def test_template_error():
    """Test TemplateError."""
    context = ErrorContext(step_name="TemplateStep", step_index=0)
    exc = TemplateError(
        "Template rendering failed",
        context,
        "Hello {{ missing_var }}!",
        ValueError("Undefined variable"),
    )

    assert isinstance(exc, StepExecutionError)
    assert "Template rendering failed" in str(exc)
    assert exc.template_content == "Hello {{ missing_var }}!"
    assert "template" in context.additional_info


def test_llm_error():
    """Test LLMError."""
    context = ErrorContext(step_name="LLMStep", step_index=0)
    exc = LLMError(
        "LLM request failed",
        context,
        "Analyze this text",
        "gpt-4o-mini",
        Exception("API error"),
    )

    assert isinstance(exc, StepExecutionError)
    assert "LLM request failed" in str(exc)
    assert exc.model_name == "gpt-4o-mini"
    assert "model" in context.additional_info
    assert "prompt_preview" in context.additional_info


def test_validation_error():
    """Test ValidationError."""
    context = ErrorContext(step_name="ValidationStep", step_index=0)
    exc = ValidationError(
        "Validation failed", context, validation_rules={"min_length": 5}
    )

    assert isinstance(exc, StepExecutionError)
    assert "Validation failed" in str(exc)
    assert exc.validation_rules == {"min_length": 5}


def test_dependency_error():
    """Test DependencyError."""
    context = ErrorContext(step_name="PipelineStep", step_index=0)
    exc = DependencyError("Missing dependency", context)

    assert not exc.is_resumable  # Dependency errors are not resumable


def test_configuration_error():
    """Test ConfigurationError."""
    context = ErrorContext(step_name="ConfigStep", step_index=0)
    exc = ConfigurationError("Invalid configuration", context)

    assert not exc.is_resumable  # Configuration errors are not resumable


def test_row_error():
    """Test RowError."""
    error = RowError(
        row_index=1,
        row_data={"id": 1, "text": "test"},
        step_name="TestStep",
        step_index=0,
        error_type="ValueError",
        error_message="Test error",
        original_error=ValueError("Test error"),
    )

    assert error.row_index == 1
    assert error.step_name == "TestStep"
    assert error.error_type == "ValueError"


def test_error_summary():
    """Test ErrorSummary."""
    summary = ErrorSummary()

    error1 = RowError(
        row_index=1,
        row_data={"id": 1},
        step_name="Step1",
        step_index=0,
        error_type="ValueError",
        error_message="Error 1",
        original_error=ValueError("Error 1"),
    )

    error2 = RowError(
        row_index=2,
        row_data={"id": 2},
        step_name="Step2",
        step_index=1,
        error_type="TypeError",
        error_message="Error 2",
        original_error=TypeError("Error 2"),
    )

    summary.add_error(error1)
    summary.add_error(error2)

    assert len(summary) == 2
    assert bool(summary)

    step1_errors = summary.get_errors_by_step("Step1")
    assert len(step1_errors) == 1
    assert step1_errors[0] == error1

    failed_indices = summary.get_failed_row_indices()
    assert set(failed_indices) == {1, 2}
